import argparse
import contextlib
import json
import os
import random
import time
from statistics import mean

import numpy as np
import torch
from erbengpt import LanguageModel, ModelConfig
from erbengptoptimizer import CombinedOptimizer, OptimizerConfig
from erbentokenizer import SEP, build_input_and_target
from tokenizers import Tokenizer
from torch.utils.flop_counter import FlopCounterMode


class TrainingConfig:
    def __init__(self, data_dir, run_dir, total_steps, job_steps,
                 optimizer_config, descent_batch, training_batch_size, use_bf16, count_flops, seed):
        self.data_dir = data_dir
        self.run_dir = run_dir
        self.total_steps = total_steps
        self.job_steps = job_steps
        self.optimizer_config: OptimizerConfig = (
            OptimizerConfig(**optimizer_config)
            if isinstance(optimizer_config, dict)
            else optimizer_config
        )
        self.descent_batch = descent_batch               # how many training batch to accumulate before running gradient descent
        self.training_batch_size = training_batch_size   # size of training batch, the "B"
        self.use_bf16 = use_bf16                         # use bf16 for computation (weight is still stored as fp32)
        self.count_flops = count_flops
        self.seed = seed

    def checkpoint_file(self):
        return self.run_dir + "/" + "model.web.ckpt"

    def metrics_file(self):
        return self.run_dir + "/" + "metrics.jsonl"

class TrainingMetrics:
    def __init__(self, metrics_file, completed_updates, optimizer: CombinedOptimizer, training_tokens, training_duration_ms, val_tokens, val_loss):
        self.metrics_file = metrics_file
        self.completed_updates = completed_updates # number of times we complete entire forward + backward training
        self.learning_rates = optimizer.learning_rates()
        self.training_tokens = training_tokens
        self.training_loss = []
        self.validation_loss = 0
        self.training_duration_ms = training_duration_ms
        self.final_val_tokens = val_tokens
        self.final_val_loss = val_loss
        self.start_time = 0
        self.events = []
        self.flops = 0

    def start(self):
        self.start_time = time.perf_counter()

    def update_duration(self):
        current = time.perf_counter()
        self.training_duration_ms += (current - self.start_time) * 1000
        self.start_time = current

    def update_step(self, train_data_batch, losses, optimizer: CombinedOptimizer, flop_counter):
        self.completed_updates += 1
        self.learning_rates = optimizer.learning_rates()
        self.training_loss.extend(losses)
        for (input, _) in train_data_batch:
            B, N = input.shape
            self.training_tokens += B * N

        if isinstance(flop_counter, FlopCounterMode):
            self.flops += flop_counter.get_total_flops()

        self.update_duration()

    def log_event(self):
        mean_loss = mean(self.training_loss) if len(self.training_loss) > 0 else float("nan")
        self.training_loss = []

        metrics = self.state_dict()
        metrics["training_loss"] = mean_loss
        metrics.pop("final_val_tokens")
        metrics.pop("final_val_loss")

        # we store in an in-memory buffer and flush as part of checkpoint
        # so that metrics.jsonl stays in sync with checkpoint state
        self.events.append(metrics)
        print(json.dumps(metrics))

    def flush_event(self):
        lines = [json.dumps(metrics) + "\n" for metrics in self.events]
        with open(self.metrics_file, "a") as file:
            file.writelines(lines)
        self.events = []

    def state_dict(self):
        state = {
            "completed_updates": self.completed_updates,
            **self.learning_rates,
            "training_tokens": self.training_tokens,
            "training_loss": self.training_loss,
            "validation_loss": self.validation_loss,
            "training_duration(ms)": self.training_duration_ms,
            "final_val_tokens": self.final_val_tokens,
            "final_val_loss": self.final_val_loss,
        }
        return state
        

@torch.no_grad()
def validate(model: LanguageModel, input, target, use_bf16, reduction = "mean") -> torch.Tensor:
    model.eval()
    return model._generate_loss(input, target, use_bf16, reduction)

@torch.no_grad()
def generate(model: LanguageModel, tokenizer: Tokenizer, prompt: str, device, max_generation = 64):
    model.eval()
    if prompt == "":
        prompt = SEP

    encoded = tokenizer.encode(prompt).ids
    sep_id = tokenizer.encode(SEP).ids[0]
    for _ in range(max_generation):
        # bound the context window size, and create a batch of 1
        input = torch.tensor(encoded[-model.config.max_sequence:], device = device).unsqueeze(0) 

        # (B, N, vocab_size)
        logits = model(input)
        # first list in batch, last element in the list
        logits = logits[0][-1]
        id = LanguageModel.select_next_token(logits, greedy = False, temperature = 1.0)
        if id == sep_id:
            break

        encoded.append(id.item())

    decoded = tokenizer.decode(encoded)
    return decoded

def create_model(tokenizer, max_sequence, feature_count, head_count, layer_count, device):
    attention_mode="sdpa"
    config = ModelConfig(tokenizer.get_vocab_size(), max_sequence, feature_count, head_count, layer_count, attention_mode)
    model = LanguageModel(config)
    model = model.to(device)
    return model

def checkpoint(ckpt_file, model: LanguageModel, optimizer: CombinedOptimizer, metrics: TrainingMetrics):
    # checkpoint model weight
    ckpt = model.save()
    ckpt.update({
        'optimizer': optimizer.state_dict(),
        'python' : random.getstate(),
        'torch' : torch.get_rng_state(),
        'numpy' : np.random.get_state(),
    })
    if torch.cuda.is_available():
        ckpt['cuda'] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        ckpt['mps'] = torch.mps.get_rng_state()

    # checkpoint training states
    ckpt['completed_updates'] = metrics.completed_updates
    ckpt['training_tokens'] = metrics.training_tokens
    ckpt['training_duration_ms'] = metrics.training_duration_ms

    ckpt_tmp = f"{ckpt_file}.tmp"
    torch.save(ckpt, ckpt_tmp)
    os.replace(ckpt_tmp, ckpt_file)
    print(f"Saved checkpoint: {ckpt_file}")

    # checkpoint metrics.jsonl
    metrics.flush_event()

def load_checkpoint(config: TrainingConfig, device) -> tuple[LanguageModel,CombinedOptimizer, TrainingMetrics]:
    ckpt = torch.load(config.checkpoint_file(), 'cpu', weights_only = False)
    model = LanguageModel.load(ckpt).to(device)
    
    optimizer = CombinedOptimizer.load(ckpt['optimizer'], list(model.parameters()), list(model.transformers.parameters()), config.optimizer_config)

    # load random state last, so that random state doesn't get updated again by
    # things like creating a new model with random weights
    random.setstate(ckpt['python'])
    torch.set_rng_state(ckpt['torch'].cpu())
    np.random.set_state(ckpt['numpy'])
    if "cuda" in ckpt:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda"]])
    if "mps" in ckpt:
        torch.mps.set_rng_state(ckpt["mps"].cpu())

    completed_steps = ckpt['completed_updates']
    training_tokens = ckpt['training_tokens']
    training_duration_ms = ckpt['training_duration_ms']

    metrics = TrainingMetrics(config.metrics_file(), completed_steps, optimizer, training_tokens, training_duration_ms, 0, 0)

    print(f"Loaded checkpoint: {config.checkpoint_file()}")
    return model, optimizer, metrics

def shuffle_training_chunks(train_ids, max_sequence):
    chunk_count = int((len(train_ids) - 1) / max_sequence) # minus 1 because we peek ahead by 1 token for target
    chunks = np.arange(chunk_count, dtype=np.int64)
    rng = random.Random(42)
    rng.shuffle(chunks)
    return chunks

def train_web_model(config: TrainingConfig, model: LanguageModel, optimizer: CombinedOptimizer,
                    train_ids, val_input, val_target, device, metrics: TrainingMetrics):
    # shuffle the chunks of train_ids
    N = model.config.max_sequence
    chunks = shuffle_training_chunks(train_ids, N)
    # start from checkpoint
    idx = metrics.completed_updates * config.descent_batch * config.training_batch_size
    
    # train the actual models
    metrics.start()
    for step in range(config.job_steps):
        # accumulate multiple forward runs, then run gradient descent once
        train_data_batch = []
        for _ in range(config.descent_batch):
            inputs = []
            target = []
            for _ in range(config.training_batch_size):
                pos = chunks[idx] * N
                idx += 1
                inputs.append(torch.tensor(train_ids[pos:pos+N], dtype = torch.long, device = device))
                target.append(torch.tensor(train_ids[pos+1:pos+1+N], dtype = torch.long, device = device))
            train_data_batch.append((torch.stack(inputs), torch.stack(target)))
        flop_counter = FlopCounterMode(display=False) if config.count_flops else contextlib.nullcontext()
        losses = model.train_batch(optimizer, train_data_batch, config.use_bf16, flop_counter)
        metrics.update_step(train_data_batch, losses, optimizer, flop_counter)

        if metrics.completed_updates % 100 == 0 or step == config.job_steps - 1:
            val_loss = validate(model, val_input, val_target, config.use_bf16)
            metrics.validation_loss = val_loss.item()
            metrics.log_event()

        # checkpoint periodically
        if metrics.completed_updates % 1000 == 0 or step == config.job_steps - 1:
            checkpoint(config.checkpoint_file(), model, optimizer, metrics)

    return metrics

def save_training_config(training_config: TrainingConfig, model: LanguageModel, load):
    config = {"training_config" : vars(training_config),
              "model_config" : vars(model.config),
              "total_parameter" : model.get_total_parameter()}
    file = training_config.run_dir + "/config.json"

    # for resume training: verify model config. training config may differ.
    if load:
        with open(file, "r") as f:
            existing_config = json.load(f)
            existing_model_config = ModelConfig.load(existing_config["model_config"])
            if vars(existing_model_config) != vars(model.config):
                raise ValueError(f"Resume Model Config doesn't match original config: {vars(model.config)}, existing: {vars(existing_model_config)}")
            # Older configs included the now-removed momentum option.
            existing_config["training_config"]["optimizer_config"].pop("sgd_momentum", None)
            existing_training_config = TrainingConfig(**existing_config["training_config"])
            if existing_training_config.data_dir != training_config.data_dir or existing_training_config.total_steps != training_config.total_steps:
                raise ValueError(f"Resume Training Config doesn't match original config: {vars(training_config)}, existing: {vars(existing_training_config)}")
            return
    
    print(f"config: {json.dumps(config, indent=2, default=vars)}")
    with open(file, "w") as f:
        json.dump(config, f, indent=2, default=vars)

# large scale validation on 1M tokens after training
def post_training_validation(training_config: TrainingConfig, model: LanguageModel, val_ids, val_batch, device):
    rng = random.Random(42)

    print("Start post-training validation")
    # aggregated
    val_tokens = 0
    val_losses = 0

    # validate a new batch until we validate 1M tokens
    while val_tokens < 1000000:
        val_input, val_target = build_input_and_target(val_ids, val_batch, model.config.max_sequence, device, rng)
        loss = validate(model, val_input, val_target, training_config.use_bf16, reduction = "sum")
        val_losses += loss.item()
        val_tokens += val_input.numel()

    average_loss_per_token = val_losses / val_tokens
    print(f"Completed post-training validation, loss: {average_loss_per_token}")
    return (average_loss_per_token, val_tokens)

def save_training_result(training_config: TrainingConfig, model: LanguageModel, metrics: TrainingMetrics):
    if metrics.completed_updates >= training_config.total_steps and metrics.final_val_tokens > 0:
        status = "completed"
    else:
        status = "in_progress"
    result = {
        "status": status,
        "parameter_count": model.get_total_parameter(),
        "metrics": metrics.state_dict(),
    }
    if training_config.count_flops:
        result["flops"] = metrics.flops
        result["flops_per_token"] = metrics.flops / metrics.training_tokens
    
    file = training_config.run_dir + "/result.json"
    with open(file, "w") as file:
        json.dump(result, file, indent=2)
    print(f"Training result: {json.dumps(result, indent=2)}")

def train_job(config: TrainingConfig, lr, device, max_sequence, feature_count, head_count, layer_count,
              load, training, final_validation=True):

    random.seed(config.seed)
    torch.manual_seed(config.seed)

    if training:
        if not load and os.path.exists(config.run_dir):
            raise ValueError(f"Run dir already exist for fresh training: {config.run_dir}")
        os.makedirs(config.run_dir, exist_ok = True)

    # get tokenizer
    file = config.data_dir + "/" + "tokenizer.json"
    tokenizer = Tokenizer.from_file(file)

    if load:
        model, optimizer, metrics = load_checkpoint(config, device)
    else:
        model = create_model(tokenizer, max_sequence, feature_count, head_count, layer_count, device)
        optimizer = CombinedOptimizer.create(list(model.parameters()), list(model.transformers.parameters()), config.optimizer_config)
        metrics = TrainingMetrics(config.metrics_file(), 0, optimizer, 0, 0, 0, 0)

    if not training:
        return model, tokenizer

    # training only after this
    save_training_config(config, model, load)

    # get the tokenized train dataset
    train_file = config.data_dir + "/" + "train.tokenized.bin"
    train_ids = np.memmap(train_file, dtype = np.uint16, mode = "r")

    # get tokenized val dataset
    val_file = config.data_dir + "/" + "val.tokenized.bin"
    val_ids = np.memmap(val_file, dtype = np.uint16, mode = "r")
    val_batch = 64
    val_input, val_target = build_input_and_target(val_ids, val_batch, model.config.max_sequence, device,
                                                   random.Random(42))

    # train and save the initial model
    metrics = train_web_model(config, model, optimizer, train_ids, val_input, val_target, 
                                device, metrics)
    if final_validation:
        metrics.final_val_loss, metrics.final_val_tokens = post_training_validation(config, model, val_ids, val_batch, device)
    save_training_result(config, model, metrics)

    return model, tokenizer

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type= str, default = "data/processed/fineweb-scale", help = "path to tokenized training data")
    parser.add_argument("--run-path", type= str, default = "./experiments/", help = "path to run directory")

    parser.add_argument("--load", action = "store_true", help = "load from checkpoint instead of starting from scratch")
    parser.add_argument("--gen-only", action = "store_true", help = "skip training, just generation")

    # model config
    parser.add_argument("--max-sequence", type = int, default = 64, help = "max token length in a training row")
    parser.add_argument("--feature-count", type = int, default = 64, help = "number of feature for each token")
    parser.add_argument("--head-count", type = int, default = 4, help = "number of attention head")
    parser.add_argument("--layer-count", type = int, default = 2, help = "number of transformer block in LLM")

    # training config
    parser.add_argument("--total-steps", type = int, default = 1000000, help = "total steps we aim for across all checkpoints")
    parser.add_argument("--job-steps", type = int, default = 500, help = "number of training steps for this job")
    parser.add_argument("--descent-batch", type = int, default = 4, help = "how many training batch to accumulate before running gradient descent")
    parser.add_argument("--training-batch-size", type = int, default = 8, help = "size of training batch, the B")
    parser.add_argument("--use-bf16", action = "store_true", help = "use bf16 for forward pass")
    parser.add_argument("--count-flops", action = "store_true", help = "count FLOPs during forward and backward")
    parser.add_argument("--seed", type = int, default = 42, help = "seed for training")
    ## optimizer config
    parser.add_argument("--adam-lr", type = float, default = 1e-3, help = "adamw optimizer learning rate")
    parser.add_argument("--adam-decay", type = float, default = 0.1, help = "adamw optimizer weight decay")
    transformer = parser.add_mutually_exclusive_group()
    transformer.add_argument("--use-muon", action="store_true", help="Muon for transformer matrices, AdamW elsewhere")
    transformer.add_argument("--use-sgd", action="store_true", help="SGD with momentum 0.9 for transformer matrices, AdamW elsewhere")
    parser.add_argument("--sgd-lr", type=float, default=0.1, help="Peak SGD learning rate")
    parser.add_argument("--sgd-decay", type=float, default=0.0, help="SGD L2 weight decay")
    parser.add_argument("--muon-lr", type = float, default = 1e-3, help = "muon optimizer learning rate")
    parser.add_argument("--muon-decay", type = float, default = 0.1, help = "muon optimizer weight decay")


    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    lr = 1e-3
    load = args.load or args.gen_only

    optimizer_config = OptimizerConfig(args.adam_lr, args.adam_decay, args.use_muon, args.muon_lr, args.muon_decay, args.total_steps,
                                       use_sgd=args.use_sgd, sgd_lr=args.sgd_lr,
                                       sgd_decay=args.sgd_decay)
    config = TrainingConfig(args.data_path, args.run_path, args.total_steps, args.job_steps, optimizer_config,
                            args.descent_batch, args.training_batch_size, args.use_bf16, args.count_flops, args.seed)
    model, tokenizer = train_job(config, lr, device, args.max_sequence, args.feature_count, 
                                 args.head_count, args.layer_count, load, not args.gen_only)

    # generate some stuff from this model
    prompt = "Baby squirrel is"
    print(f"\nGenerating from {prompt}:")
    output = generate(model, tokenizer, prompt, device, max_generation = 120)
    print(output)

import contextlib
import copy

import pytest
import torch
import torch.nn.functional as F
from erbengpt import (
    LanguageModel,
    ModelConfig,
    causal_attention_multi_head,
)
from erbengptname import (
    generate,
    load,
    prepare_batch,
    save,
    validate_all,
)
from erbengptoptimizer import CombinedOptimizer, OptimizerConfig
from erbentokenizer import CharacterTokenizer


@pytest.fixture(params=["adamw", "muon", "sgd"])
def optimizer_config(request):
    return OptimizerConfig(1e-3, 0.1, request.param == "muon", 2e-3, 0.2, 1000,
                           use_sgd=request.param == "sgd")

def test_optimizer(dataset, optimizer_config):
    (chars, max_sequence, _, _) = dataset
    
    # train on 8 dataset, validate all
    tokenizer = CharacterTokenizer(chars)
    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    optimizer = CombinedOptimizer.create(list(model.parameters()), list(model.transformers.parameters()), optimizer_config)

    # verify that each parameter is assigned to one optimizer
    p_set = {p for p in model.parameters() if p.requires_grad}

    adam_params = { p for group in optimizer.adamw.param_groups for p in group["params"]}
    matrices = {p for p in model.transformers.parameters() if p.requires_grad and p.dim() == 2}
    if optimizer_config.use_sgd:
        assert isinstance(optimizer.sgd, torch.optim.SGD)
        assert optimizer.muon is None
        assert optimizer.sgd.param_groups[0]["momentum"] == 0.9
        other = optimizer.sgd
    elif optimizer_config.use_muon:
        assert isinstance(optimizer.muon, torch.optim.Muon)
        assert optimizer.sgd is None
        other = optimizer.muon
    else:
        assert optimizer.muon is optimizer.sgd is None
        assert adam_params == p_set
        return

    assert {p for group in other.param_groups for p in group["params"]} == matrices
    assert adam_params == p_set - matrices


def test_optimizer_modes_are_exclusive():
    with pytest.raises(ValueError, match="either Muon or SGD"):
        OptimizerConfig(1e-3, 0.1, True, 2e-3, 0.2, 1000, use_sgd=True)


def test_sgd_updates_only_transformer_matrices():
    matrix = torch.nn.Parameter(torch.ones(2, 2))
    bias = torch.nn.Parameter(torch.ones(2))
    embedding = torch.nn.Parameter(torch.ones(3, 2))
    config = OptimizerConfig(0.00375, 0.3, False, 0.012, 0.06, 6104,
                             use_sgd=True, sgd_lr=0.1)
    optimizer = CombinedOptimizer.create([matrix, bias, embedding], [matrix, bias], config)
    assert optimizer.adamw.param_groups[0]["weight_decay"] == 0.3
    assert optimizer.adamw.param_groups[1]["weight_decay"] == 0.0
    assert optimizer.learning_rates()["adamw_learning_rate"] == pytest.approx([0.000375] * 2)

    # The second gradient is zero, so only momentum can move the matrix.
    matrix.grad = torch.ones_like(matrix)
    optimizer.step()
    torch.testing.assert_close(matrix, torch.full_like(matrix, 0.99))
    matrix.grad = torch.zeros_like(matrix)
    second_lr = 0.1 * (0.1 + 0.9 / 200)
    optimizer.step()
    torch.testing.assert_close(matrix, torch.full_like(matrix, 0.99 - second_lr * 0.9))


def test_train_model_batch(dataset, optimizer_config):
    (chars, max_sequence, train_data, _) = dataset

    # train_data with 8 names
    train_data = ['aukai', 'ellanore', 'liem', 'aquarius', 'joangel', 'wryn', 'isabela', 'astryd']

    # train on 8 dataset, validate all
    tokenizer = CharacterTokenizer(chars)
    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    optimizer = CombinedOptimizer.create(list(model.parameters()), list(model.transformers.parameters()), optimizer_config)
    train_batch = 32

    loss = validate_all(model, tokenizer, train_data, 8)
    print(f"loss before batch train: {loss}")

    # training batch
    names = []
    for name_idx in range(train_batch):
        names.append(train_data[name_idx % len(train_data)])
        name_idx += 1

    # forward pass - run model on prefix, generate loss against target
    for _ in range(100):
        data_batch = []
        for _ in range(4):
            data_batch.append(prepare_batch(names, tokenizer))
        model.train_batch(optimizer, data_batch, False, contextlib.nullcontext())
    
    loss = validate_all(model, tokenizer, train_data, 8)
    print(f"loss after batch train: {loss}")

    # now verify save & load of CombinedOptimizer
    # capcutre current state as source of truth
    state = copy.deepcopy(optimizer.state_dict())
    print(state.keys())

    # load another optimizer
    optimizer2 = CombinedOptimizer.load(optimizer.state_dict(), list(model.parameters()), list(model.transformers.parameters()), optimizer_config)

    # verify state matches exactly
    torch.testing.assert_close(state, optimizer2.state_dict(), rtol=0, atol=0) 

    # check zero_grad clears the gradient
    gradient_count = sum(p.numel() for p in model.parameters() if p.grad is not None)
    assert gradient_count > 0
    optimizer.zero_grad()
    gradient_count = sum(p.numel() for p in model.parameters() if p.grad is not None)
    assert gradient_count == 0

def test_causal_mask(tokenizer):
    # compare 2 name with same prefix
    names = ["emma", "emmy"]
    max_sequence = 5

    with(torch.no_grad()):
        config = ModelConfig(tokenizer.vocab_size, max_sequence)
        model = LanguageModel(config)
        input = [tokenizer.encode(tokenizer.SEP + name) for name in names]
        input = torch.stack(input)
        logits = model(input)  # [batch, max(len(name))+1, vocab_size]

    # SEP, e, m, m should match
    for i in range(4):
        torch.testing.assert_close(logits[0][i], logits[1][i])

def test_save_load(tmp_path, tokenizer):
    name = "emma"
    max_sequence = 5

    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model1 = LanguageModel(config)
    input = tokenizer.encode(tokenizer.SEP + name)
    input = torch.stack([input])
    with torch.no_grad():
        logits_old = model1(input)

    # save & load
    file = tmp_path / "ckpt.file"
    save(model1, tokenizer, file)
    model2, tokenizer2 = load(file)

    # verify model metadata are the same
    assert tokenizer.chars == tokenizer2.chars
    assert model1.config.max_sequence == model2.config.max_sequence
    assert model1.config.feature_count == model2.config.feature_count
    assert model1.config.head_count == model2.config.head_count
    assert model1.config.layer_count == model2.config.layer_count
    assert model1.config.attention_mode == model2.config.attention_mode

    # verify logits are the same
    with torch.no_grad():
        logits_new = model2(input)
    torch.testing.assert_close(logits_old, logits_new)

def test_gradient(tokenizer):
    names = ["emma", "em"]
    max_sequence = 5

    # train a small model with 1 step
    config = ModelConfig(tokenizer.vocab_size, max_sequence, 4, 1, 1)
    model = LanguageModel(config)
    (input, target) = prepare_batch(names, tokenizer)
    loss = model._generate_loss(input, target)
    loss.backward()

    # verify the gradient is not None and is finite
    for (name, params) in model.named_parameters():
        assert params.grad is not None, f"grad is None for {name}"
        assert torch.isfinite(params.grad).all(), f"grad is not finite for {name}, grad: {params.grad}"

def causal_attention_helper(B, HC, N, HS, device):
    q = torch.randn(B, HC, N, HS, requires_grad = True, device = device)
    k = torch.randn(B, HC, N, HS, requires_grad = True, device = device)
    v = torch.randn(B, HC, N, HS, requires_grad = True, device = device)
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)

    # calculate attention using our utility vs pytorch native
    attention1 = causal_attention_multi_head(q, k, v)
    attention2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal = True)
    torch.testing.assert_close(attention1, attention2, msg = f"attention doesn't match: {attention1}, {attention2}")

    # do a backward run and verify gradient also match
    attention1.sum().backward()
    attention2.sum().backward()
    torch.testing.assert_close(q.grad, q2.grad, msg = f"q gradient doesn't match: {q.grad}, {q2.grad}")
    torch.testing.assert_close(k.grad, k2.grad, msg = f"k gradient doesn't match: {k.grad}, {k2.grad}")
    torch.testing.assert_close(v.grad, v2.grad, msg = f"v gradient doesn't match: {v.grad}, {v2.grad}")

def test_causal_attention():
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for device in devices:
        causal_attention_helper(B=10, HC = 4, N=10, HS=16, device=device)
        causal_attention_helper(B=10, HC = 4, N=1, HS=16, device=device)
        causal_attention_helper(B=1, HC = 4, N=1, HS=16, device=device)

def model_shape_helper(names, tokenizer):
    max_sequence = max(len(name) for name in names) + 1
    B = len(names)
    N = max_sequence
    V = tokenizer.vocab_size

    # assert input shape (skip padding for now)
    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    input = [tokenizer.encode(tokenizer.SEP + name) for name in names]
    input = torch.stack(input)
    assert input.shape == torch.Size((B, N))

    # assert logits shape
    with torch.no_grad():
        logits = model(input)
    assert logits.shape == torch.Size((B, N, V))

def test_model_shape(tokenizer):
    # create input of 2 names
    model_shape_helper(["emma", "tony"], tokenizer)

    # empty string, batch of 1
    model_shape_helper([""], tokenizer)

def test_parameter_count(tokenizer):
    names = ["emma", "tony"]
    max_sequence = max(len(name) for name in names) + 1
    V = tokenizer.vocab_size

    config = ModelConfig(tokenizer.vocab_size, max_sequence, feature_count = 24, head_count = 3, layer_count = 3)
    model = LanguageModel(config)
    D = config.feature_count
    hc = config.head_count
    H = int(D / hc)
    L = config.layer_count

    # token embedding: each V embeds to D
    token_embedding = V * D

    # positional embedding: max_sequence embeds -> D
    position_embedding = max_sequence * D

    # Transformer
    transformer = 0

    # 0. layer norm
    transformer += 2 * D

    # 1. single head (Q, K, V), each one is a linear layer that converts D -> H,
    # so D * H for weight (no bias)
    attention = (D * H) * 3

    # 2. multiple heads
    attention *= hc
    transformer += attention

    # 3. output linear projection: feature count -> feature count
    output = D * D
    transformer += output

    # 4. MLP (linear up + linear down) w/ layer norm
    mlp = 0
    mlp += 2 * D # layer norm
    mlp += D * D * 4 + 4 * D # D -> 4 * D
    mlp += D * D * 4 + D # 4 * D -> D
    transformer += mlp

    # 5. layer count multiplier
    transformer *= L

    # Output linear w/ layer norm
    output_processing = 2 * D
    # Linear projection from D -> vocab
    output_processing += D * V + V

    # get final parameter count, and assert it matches
    count = token_embedding + position_embedding + transformer + output_processing
    assert count == model.get_total_parameter()

def test_generation(tokenizer):

    logits = torch.tensor([1, 5, 2])
    new_token = LanguageModel.select_next_token(logits, True, 1.0)
    assert new_token == 1

    max_sequence = 10

    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    names = generate(model, tokenizer, greedy=True)

    assert len(set(names)) == 1

def test_invalid_generation_temperature(tokenizer):
    max_sequence = 10

    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    with pytest.raises(ValueError):
        generate(model, tokenizer, temperature = 0.0)

def test_manual_vs_sdpa_attention(tokenizer):
    names = ["emma", "henry", "natalie"]
    max_sequence = max(len(name) for name in names) + 1

    # create model 2 to be a clone of model1, but use sdpa
    config1 = ModelConfig(tokenizer.vocab_size, max_sequence, attention_mode = "manual")
    model1 = LanguageModel(config1)
    config2 = ModelConfig(tokenizer.vocab_size, max_sequence, attention_mode = "sdpa")
    model2 = LanguageModel(config2)
    model2.load_state_dict(copy.deepcopy(model1.state_dict()))

    # generate loss on both models - should look similar
    (input, target) = prepare_batch(names, tokenizer)
    loss1 = model1._generate_loss(input, target)
    loss2 = model2._generate_loss(input, target)
    torch.testing.assert_close(loss1, loss2, msg = f"loss should be similar: loss1: {loss1}, loss2: {loss2}")

    # calculate gradient for loss - should be similar
    loss1.backward()
    loss2.backward()
    parameters1 = {name : p.grad for name, p in model1.named_parameters()}
    parameters2 = {name : p.grad for name, p in model2.named_parameters()}

    assert parameters1.keys() == parameters2.keys(), "parameters key not equal)"
    for (name, p1) in parameters1.items():
        p2 = parameters2[name]
        assert p1 is not None
        assert p2 is not None
        torch.testing.assert_close(p1, p2, msg = f"grad should be similar for {name}: grad1: {p1}, grad2: {p2}")

def test_tokenizer(tokenizer):
    input = "emma"
    encoded = tokenizer.encode(input)
    assert encoded.dtype == torch.long
    decoded = tokenizer.decode(encoded)
    assert input == decoded

def test_prepare_batch(tokenizer):
    names = ["emma", "al"]
    (input, target) = prepare_batch(names, tokenizer)
    
    expected_input = torch.tensor([[26, 4, 12, 12, 0], [26, 0, 11, 26, 26]])
    expected_target = torch.tensor([[4, 12, 12, 0, 26], [0, 11, 26, -100, -100]])
    torch.testing.assert_close(input, expected_input)
    torch.testing.assert_close(target, expected_target)

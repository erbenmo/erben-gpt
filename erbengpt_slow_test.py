import copy
import time

import pytest
import torch
import torch.nn.functional as F
from torch.optim.adam import Adam

from erbengpt import LanguageModel, ModelConfig
from erbengptname import train_naming, validate_all
from erbentokenizer import CharacterTokenizer


@pytest.mark.slow
def test_small_model(dataset):
    (chars, max_sequence, train_data, val_data) = dataset

    steps = 10000

    # train_data with 8 names
    train_data = ['aukai', 'ellanore', 'liem', 'aquarius', 'joangel', 'wryn', 'isabela', 'astryd']
    print(train_data)

    # train on 8 dataset, validate all
    tokenizer = CharacterTokenizer(chars)

    config = ModelConfig(tokenizer.vocab_size, max_sequence)
    model = LanguageModel(config)
    optimizer = Adam(model.parameters(), lr=1e-3)
    train_naming(model, optimizer, tokenizer, train_data, val_data, steps)

    loss = validate_all(model, tokenizer, val_data, 256)
    print(f"Final loss: {loss}")

    loss = validate_all(model, tokenizer, train_data, 8)
    assert 0.291 <= loss <= 0.292


def attention_benchmark_helper(tokenizer, N):
    # create 2 array with different attention (manual vs sdpa) but same weight
    config1 = ModelConfig(tokenizer.vocab_size, N, feature_count = 32, head_count = 4, layer_count = 2, attention_mode = "manual")
    model1 = LanguageModel(config1)
    config2 = ModelConfig(tokenizer.vocab_size, N, feature_count = 32, head_count = 4, layer_count = 2, attention_mode = "sdpa")
    model2 = LanguageModel(config2)
    model2.load_state_dict(copy.deepcopy(model1.state_dict()))

    # prepare dataset and warm up
    B = 32
    input = torch.randint(0, tokenizer.vocab_size, (B, N))
    target = torch.randint(0, tokenizer.vocab_size, (B, N))
    for model in [model1, model2]:
        for _ in range(10):
            model.zero_grad(set_to_none=True)
            logits = model(input)
            logits = logits.transpose(1, 2)
            loss = F.cross_entropy(logits, target)
            loss.backward()

    # now start the full run
    for model in [model1, model2, model1, model2]:
        times = []
        for _ in range(100):
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            logits = model(input)
            logits = logits.transpose(1, 2)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        print(f"N = {N}, {model.config.attention_mode} avg latency: {sum(times) / len(times) * 1000} ms")


@pytest.mark.benchmark
def test_attention_benchmark(tokenizer):
    attention_benchmark_helper(tokenizer, N = 16)
    attention_benchmark_helper(tokenizer, N = 128)

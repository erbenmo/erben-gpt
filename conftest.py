import pytest

from erbengptname import download_dataset, split_dataset
from erbentokenizer import CharacterTokenizer


@pytest.fixture
def dataset():
    dataset = download_dataset()
    chars = sorted(set("".join(dataset)))
    max_sequence = max(len(name) for name in dataset) + 1

    train_data, val_data = split_dataset(dataset)
    yield (chars, max_sequence, train_data, val_data)


@pytest.fixture
def tokenizer():
    chars = [chr(c) for c in range(ord('a'), ord('z') + 1)]
    tokenizer = CharacterTokenizer(chars)
    yield tokenizer

import torch  # noqa: I001
import pytest
from erbengptoptimizer import OptimizerConfig
from erbengptweb import train_job, load_checkpoint, TrainingConfig

@pytest.mark.parametrize("mode", ["adamw", "muon", "sgd"])
def test_checkpoint_resume_correctness(tmp_path, mode):
    device = torch.device("cpu")

    total_steps = 6
    lr = 1e-3

    # first train a model
    path1 = str(tmp_path / "run-1")
    max_sequence = 16
    feature_count = 64
    head_count = 4
    layer_count = 2
    data_path = "data/processed/fineweb-scale"

    optimizer_config = OptimizerConfig(adam_lr = 1e-3, adam_decay = 0.1, use_muon = mode == "muon",
                                       muon_lr = 1e-3, muon_decay = 0.1, total_steps = total_steps,
                                       use_sgd=mode == "sgd")
    config1 = TrainingConfig(data_path, path1, total_steps, total_steps, optimizer_config, 
                             descent_batch = 2, training_batch_size = 2, use_bf16 = False, count_flops = False, seed = 42)
    train_job(config1, lr, device, max_sequence, feature_count, head_count, layer_count, 
              load=False, training=True, final_validation=False)

    # then train model 2 using repeated save & load
    count = 3
    assert total_steps % count == 0
    steps = total_steps // count
    path2 = str(tmp_path / "run-2")
    config2 = TrainingConfig(data_path, path2, total_steps, steps, optimizer_config,
                             descent_batch = 2, training_batch_size = 2, use_bf16 = False, count_flops = False, seed = 42)
    for i in range(count):
        load = i > 0
        train_job(config2, lr, device, max_sequence, feature_count, head_count, layer_count,
                  load=load, training=True, final_validation=False)

    # load both models checkpoints
    model1, optimizer1, metrics1 = load_checkpoint(config1, device)
    model2, optimizer2, metrics2 = load_checkpoint(config2, device)

    # assert the 2 models have the same weight
    torch.testing.assert_close(model1.state_dict(), model2.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(optimizer1.state_dict(), optimizer2.state_dict(), rtol=0, atol=0)
    assert metrics1.completed_updates == metrics2.completed_updates == total_steps
    assert metrics1.training_tokens == metrics2.training_tokens
    expected = {"adamw_learning_rate"}
    if mode != "adamw":
        expected.add("muon_learning_rate" if mode == "muon" else "sgd_learning_rate")
    assert set(metrics2.learning_rates) == expected

from __future__ import annotations

from collections.abc import Iterator

from torch.nn import Parameter
from torch.optim import AdamW, Muon, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
)


@staticmethod
def create_lr_scheduler(optimizer: Optimizer, lr, total_steps) -> LRScheduler:
    # warm up: linear scale up from min to peak
    start_factor = 0.1
    min_lr = start_factor * lr
    end_factor = 1.0
    warmup_iters = min(200, total_steps - 1)
    linear_lr = LinearLR(optimizer, start_factor, end_factor, warmup_iters)

    # cosine decay from peak to min
    cosine_lr = CosineAnnealingLR(optimizer, total_steps - warmup_iters, min_lr)

    # combine both
    milestones=[warmup_iters]
    return SequentialLR(optimizer, [linear_lr, cosine_lr], milestones)

class OptimizerConfig:
    def __init__(self, adam_lr, adam_decay, use_muon, muon_lr, muon_decay, total_steps):
        self.adam_lr = adam_lr
        self.adam_decay = adam_decay
        self.use_muon = use_muon
        self.muon_lr = muon_lr
        self.muon_decay = muon_decay
        self.total_steps = total_steps

# wrapper for adamw + muon + their learning rate scheduler
class CombinedOptimizer:
    def __init__(self, adamw: Optimizer, adam_lr_scheduler: LRScheduler, muon: Optimizer, muon_lr_scheduler: LRScheduler):
        self.adamw = adamw
        self.adamw_lr_scheduler = adam_lr_scheduler
        self.muon = muon
        self.muon_lr_scheduler = muon_lr_scheduler

    def zero_grad(self):
        self.adamw.zero_grad()
        if self.muon is not None:
            self.muon.zero_grad()
    
    def step(self):
        self.adamw.step()
        self.adamw_lr_scheduler.step()
        if self.muon is not None:
            self.muon.step()
        if self.muon_lr_scheduler is not None:
            self.muon_lr_scheduler.step()

    def state_dict(self):
        state = {
            "adamw": self.adamw.state_dict(),
            "adamw_lr_scheduler": self.adamw_lr_scheduler.state_dict(),
            "muon": self.muon.state_dict(),
            "muon_lr_scheduler": self. muon_lr_scheduler.state_dict(),
        }
        return state

    # Muon/AdamW for 2d matrix in transformer: attention & MLP weight
    # AdamW optimizer for 1d vector like bias
    @staticmethod
    def create(model_parameters: list[Parameter], transformer_parameters: list[Parameter], config: OptimizerConfig) -> CombinedOptimizer:
        if config.use_muon:
            muon_params = [p for p in transformer_parameters if p.requires_grad and p.dim() >= 2]
        else:
            muon_params = []
        muon_set = set(muon_params)
        
        adam_matrices = [p for p in model_parameters if p.requires_grad and p.dim() >= 2 and p not in muon_set]
        adam_vectors = [p for p in model_parameters if p.requires_grad and p.dim() <= 1]
        adam = AdamW([
            {'params': adam_matrices, 'weight_decay': config.adam_decay},
            {'params': adam_vectors, 'weight_decay': 0.0}
            ], config.adam_lr)
        adam_scheduler = create_lr_scheduler(adam, config.adam_lr, config.total_steps)
        
        muon = Muon([
            {'params': muon_params, 'weight_decay': config.muon_decay},
        ], config.muon_lr)
        muon_scheduler = create_lr_scheduler(muon, config.muon_lr, config.total_steps)

        return CombinedOptimizer(adam, adam_scheduler, muon, muon_scheduler)

    @staticmethod
    def load(state, model_parameters: list[Parameter], transformer_parameters: list[Parameter], config: OptimizerConfig) -> CombinedOptimizer:
        # order is important. we want to create lr schduler before loading the optimizer (with LR) from checkpoint. because:
        # 1) creating lr scheduler will reset optimizer's LR. Loading optimizer from checkpoint will correct the value
        # 2) loading scheduler from checkpoint in the end will update the lr in scheduler, but it does not update lr in optimizer (which seems stupid)
        optimizer = CombinedOptimizer.create(model_parameters, transformer_parameters, config)
        optimizer.adamw.load_state_dict(state['adamw'])
        optimizer.adamw_lr_scheduler.load_state_dict(state['adamw_lr_scheduler'])
        optimizer.muon.load_state_dict(state['muon'])
        optimizer.muon_lr_scheduler.load_state_dict(state['muon_lr_scheduler'])

        return optimizer

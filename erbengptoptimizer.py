from __future__ import annotations

from torch.nn import Parameter
from torch.optim import SGD, AdamW, Muon, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
)


SGD_MOMENTUM = 0.9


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
    def __init__(self, adam_lr, adam_decay, use_muon, muon_lr, muon_decay, total_steps,
                 use_sgd=False, sgd_lr=0.1, sgd_decay=0.0):
        if use_muon and use_sgd:
            raise ValueError("Choose either Muon or SGD for transformer matrices")
        self.adam_lr = adam_lr
        self.adam_decay = adam_decay
        self.use_muon = use_muon
        self.muon_lr = muon_lr
        self.muon_decay = muon_decay
        self.total_steps = total_steps
        self.use_sgd = use_sgd
        self.sgd_lr = sgd_lr
        self.sgd_decay = sgd_decay


# AdamW plus an optional optimizer for the transformer matrices.
class CombinedOptimizer:
    def __init__(self, adamw: Optimizer, adam_lr_scheduler: LRScheduler,
                 muon=None, muon_lr_scheduler=None, sgd=None, sgd_lr_scheduler=None):
        self.adamw = adamw
        self.adamw_lr_scheduler = adam_lr_scheduler
        self.muon = muon
        self.muon_lr_scheduler = muon_lr_scheduler
        self.sgd = sgd
        self.sgd_lr_scheduler = sgd_lr_scheduler

    def _active(self):
        yield "adamw", self.adamw, self.adamw_lr_scheduler
        if self.muon is not None:
            yield "muon", self.muon, self.muon_lr_scheduler
        if self.sgd is not None:
            yield "sgd", self.sgd, self.sgd_lr_scheduler

    def zero_grad(self):
        for _, optimizer, _ in self._active():
            optimizer.zero_grad()

    def step(self):
        for _, optimizer, scheduler in self._active():
            optimizer.step()
            scheduler.step()

    def learning_rates(self):
        return {name + "_learning_rate": scheduler.get_last_lr()
                for name, _, scheduler in self._active()}

    def state_dict(self):
        state = {}
        for name, optimizer, scheduler in self._active():
            state[name] = optimizer.state_dict()
            state[name + "_lr_scheduler"] = scheduler.state_dict()
        return state

    @staticmethod
    def create(model_parameters: list[Parameter], transformer_parameters: list[Parameter], config: OptimizerConfig) -> CombinedOptimizer:
        # Both hybrids use exactly the same attention and MLP weights.
        matrices = []
        if config.use_muon or config.use_sgd:
            matrices = [p for p in transformer_parameters if p.requires_grad and p.dim() == 2]
        matrix_set = set(matrices)

        adam_matrices = [p for p in model_parameters if p.requires_grad and p.dim() >= 2 and p not in matrix_set]
        adam_vectors = [p for p in model_parameters if p.requires_grad and p.dim() <= 1]
        adam = AdamW([
            {'params': adam_matrices, 'weight_decay': config.adam_decay},
            {'params': adam_vectors, 'weight_decay': 0.0}
        ], config.adam_lr)
        adam_scheduler = create_lr_scheduler(adam, config.adam_lr, config.total_steps)

        if config.use_sgd:
            sgd = SGD(matrices, lr=config.sgd_lr, momentum=SGD_MOMENTUM,
                      weight_decay=config.sgd_decay)
            scheduler = create_lr_scheduler(sgd, config.sgd_lr, config.total_steps)
            return CombinedOptimizer(adam, adam_scheduler, sgd=sgd, sgd_lr_scheduler=scheduler)

        if config.use_muon:
            muon = Muon(matrices, lr=config.muon_lr, weight_decay=config.muon_decay)
            scheduler = create_lr_scheduler(muon, config.muon_lr, config.total_steps)
            return CombinedOptimizer(adam, adam_scheduler, muon, scheduler)

        return CombinedOptimizer(adam, adam_scheduler)

    @staticmethod
    def load(state, model_parameters: list[Parameter], transformer_parameters: list[Parameter], config: OptimizerConfig) -> CombinedOptimizer:
        # order is important. we want to create lr schduler before loading the optimizer (with LR) from checkpoint. because:
        # 1) creating lr scheduler will reset optimizer's LR. Loading optimizer from checkpoint will correct the value
        # 2) loading scheduler from checkpoint in the end will update the lr in scheduler, but it does not update lr in optimizer (which seems stupid)
        combined = CombinedOptimizer.create(model_parameters, transformer_parameters, config)
        for name, optimizer, scheduler in combined._active():
            optimizer.load_state_dict(state[name])
            scheduler.load_state_dict(state[name + "_lr_scheduler"])
        return combined

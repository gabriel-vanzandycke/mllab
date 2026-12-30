
from enum import IntFlag
import os

from lightning.pytorch import LightningModule
import torch.nn as nn
from torch.utils.data import DataLoader

from mllab.utils import TorchDataset


MAX_WORKERS = 8

class DictObject(dict):
    def __getattr__(self, name):
        if name in dir(self):
            raise AttributeError(f"{name} cannot be retrieved as attribute. Use '[{name}]' instead")
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

def resolve_stages(config):
    """Evaluate each stage's overrides independently against the CLI-adjusted config."""
    plan = config.get("stages") or {"main": {}}
    last = next(reversed(plan))
    # None skips a stage. Only a final {} reuses the built config; `config | opts` builds fresh modules.
    stages = {name: config if name == last and not opts else config | opts for name, opts in plan.items() if opts is not None}
    # Each fit gets its settings, not the experiment-wide stage plan.
    return {name: {k: v for k, v in stage.items() if k != "stages"} for name, stage in stages.items()}

class Scope(IntFlag):
    TRAIN   = 1
    VAL     = 2
    TEST    = 4
    PREDICT = 8
    ALL     = -1


class PyConfigModule(LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = DictObject(config)
        ops = self.config.operations
        self.operations = nn.ModuleList((op for op in ops.values() if op is not None) if isinstance(ops, dict) else ops)

        self.training_step   = StepFunctionFactory(self, Scope.TRAIN, list(self.config.subsets['train'].keys()))
        self.validation_step = StepFunctionFactory(self, Scope.VAL,   list(self.config.subsets['val'].keys()))
        self.test_step       = StepFunctionFactory(self, Scope.TEST,  list(self.config.subsets['test'].keys()))

        self.train_dataloader   = DataLoadersFactory(self, Scope.TRAIN, self.config.subsets['train'])
        self.val_dataloader     = DataLoadersFactory(self, Scope.VAL,   self.config.subsets['val'])
        self.test_dataloader    = DataLoadersFactory(self, Scope.TEST,  self.config.subsets['test'])
        self.predict_dataloader = DataLoadersFactory(self, Scope.PREDICT,  self.config.subsets['test'])

        self.save_hyperparameters(config)

    @property
    def metrics(self):
        return self.config.get("metrics", ["loss"])

    def forward(self, batch, scope):
        for operation in self.operations:
            if operation is not None and operation.scope & scope:
                operation(batch)
        return batch

    def predict_step(self, batch, batch_idx):
        return self(batch, scope=Scope.PREDICT)

    def configure_optimizers(self):
        optimizer = self.config.optimizer(self.parameters())
        scheduler = self.config.get("scheduler")
        if scheduler is None:
            return optimizer
        # The dict keeps Lightning options (e.g. monitor for ReduceLROnPlateau) separate from PyTorch scheduler arguments.
        if isinstance(scheduler, dict):
            scheduler = {**scheduler, "scheduler": scheduler["scheduler"](optimizer)}
        else:
            scheduler = scheduler(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return LazyBatch(batch, device=device)

    # def on_load_checkpoint(self, checkpoint): (called after __init__ on load_from_checkpoint)
    #    return super().on_load_checkpoint(checkpoint)
    # def on_save_checkpoint(self, checkpoint):
    #     return super().on_save_checkpoint(checkpoint)

class DataLoadersFactory():
    __code__ = None
    def __init__(self, module, scope, subsets):
        self.module = module
        self.subsets = subsets
        self.num_workers = self.module.config.get('num_workers', min((os.cpu_count() or 1) - 1, MAX_WORKERS))
        self.batch_size = self.module.config.get('batch_size') if scope == Scope.TRAIN else 1
        self.is_training = scope == Scope.TRAIN
    def __call__(self, sampler=None):
        dataloaders = [
            DataLoader(
                TorchDataset(subset),
                sampler=sampler,
                batch_size=self.batch_size,
                shuffle=self.is_training,
                drop_last=self.is_training,
                num_workers=self.num_workers,
                persistent_workers=True if self.num_workers else False,
            ) for _, subset in self.subsets.items()
        ]
        return dataloaders[0] if len(dataloaders) == 1 else dataloaders

class StepFunctionFactory:
    __code__ = None
    def __init__(self, module, scope, cycle_names):
        self.module = module
        self.scope = scope
        self.cycle_names = cycle_names
        self.batch_size = self.module.config.get('batch_size') if scope == Scope.TRAIN else 1
    def __call__(self, batch, batch_idx, dataloader_idx=0):
        batch = self.module(batch, scope=self.scope)
        name = self.cycle_names[dataloader_idx]
        self.module.log_dict({
            f'{name}_{metric}': batch.get(metric) for metric in self.module.metrics if metric in batch
        }, add_dataloader_idx=False, on_epoch=True, on_step=False, batch_size=self.batch_size)
        return batch


class LazyBatch(dict):
    def __init__(self, batch, device=None):
        super().__init__(batch)
        self.device = device
    def __getitem__(self, name):
        return super().__getitem__(name).to(self.device)

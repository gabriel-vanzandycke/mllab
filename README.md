# MLLab

Machine-learning experimentation library providing a task-agnostic framework to support task-specific projects. It implements config loading, data loaders, training loops, logging, and checkpointing leveraging PyTorch Lightning.

In this library, each step of the training loop runs a sequence of operations (implementing `mllab.operations.Operation`) that mutate a shared `batch` dict in place performing data-augmentation, forward pass and metrics computation. This avoids rigid function signatures, making it easy to add, swap, or toggle operations from the config.

## Usage

Add `mllab` as a dependency of your task-specific project with:

```bash
uv add "mllab[pytorch] @ git+https://github.com/gabriel-vanzandycke/mllab"
```

Implement necessary datasets, models, losses, and metrics objects with the following layout:

```
<project>/
  configs/<task>.py   # experiment config (one per experiment)
  tasks/<task>.py     # task-specific operations (targets, losses, metrics, decoding)
  models/             # reusable backbones and layers (non-task-specific)
```

> The config file must define the following keys:
>
> - `subsets`: a dictionary mapping `'train'`, `'val'`, and `'test'` to dicts mapping subset names to `mlworkflow.Dataset` objects.
> - `operations`: the operations mutating the dataset batches to provide a scalar `'loss'` for supervision.
> - `optimizer`: callable accepting model parameters (e.g. `partial(torch.optim.Adam, lr=1e-3)`)
> - `batch_size`: training batch size (evaluation uses `1`)

And run your experiment with:

```
python -m mllab configs/<task>.py [--epochs N] [--kwargs "k=v;..."]
```

## Example

`configs/segmentation.py` in a task project:

```python
from functools import partial

import torch
import mllab.operations
import tasks.segmentation

batch_size = 16
lr = 1e-3
subsets = tasks.segmentation.build_subsets()  # {'train': {'train': ds}, 'val': {'val': ds}, 'test': {'test': ds}}

operations = [
    mllab.operations.Permute(),                    # NHWC -> NCHW
    mllab.operations.NormalizeInput(),
    mllab.operations.MobilenetV3Backbone(num_classes=2),  # writes batch['logits']
    mllab.operations.ComputeLoss(torch.nn.CrossEntropyLoss(reduction='none')),
    mllab.operations.ReduceLoss(),                 # batch['loss'] -> scalar
]

epochs = 40
optimizer = partial(torch.optim.Adam, lr=lr)
scheduler = partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=epochs, eta_min=.01 * lr)
```

`--epochs` overrides `epochs` and recomputes dependent arguments such as `T_max`. Omit `scheduler` or set it to `None` for constant LR.
For Lightning options, use e.g. `scheduler = dict(scheduler=partial(torch.optim.lr_scheduler.ReduceLROnPlateau, patience=4), monitor="validation_loss")`.

## Stages

Define `stages` as an ordered dict of overrides of the CLI-adjusted config:

```python
pretext = False
operations = {
    "encoder": models.ResNetEncoder(),
    "matcher": tasks.matching.MatchViews() if pretext else None,
    "detector": tasks.segmentation.Head() if not pretext else None,
}
stages = {"pretraining": dict(pretext=True, epochs=15, lr=3e-4), "supervised": {}}
```

Select datasets, heads and losses using `pretext`. Each override re-evaluates dependent expressions and each stage gets a fresh Trainer and optimizer.
With an operations dict, parameterized operations load the most recent earlier state with the same key, strictly (including buffers), regardless of type or position.
Use distinct keys for independently initialized heads. Lists still execute in order but do not participate in named transfer.
The default CSV logger writes each stage under `<run_dir>/<stage_name>/`. Omit `stages` or use `{}` for a single stage named `main`. An explicit `logger` controls its own output location.

## How it works

- **Config**: a Python file parsed by [`astconfig`](https://github.com/gabriel-vanzandycke/astconfig). Top-level globals are experiment parameters, overridable via `--kwargs`, can import local modules (`tasks.`*, `models.*`).
- **Operations**: `mllab.operations.Operation` subclasses (`nn.Module`) whose `forward(batch)` mutates the shared `batch` dict in place. Each op has a `scope` (`mllab.Scope`: `TRAIN`, `VAL`, `TEST`, `PREDICT`, default `ALL`) controlling when it runs; `None` entries are skipped.
- **Lazy batch**: `LazyBatch` wraps each batch dict and moves tensors to the target device only on access, avoiding transfers for unread keys.
- **Training loop**: `mllab.PyConfigModule` wraps the config as a Lightning module, creates one dataloader per subset entry, runs matching-scope operations per step,  
and logs scalar `batch['loss']` per epoch as `<subset_name>_loss`. By default, CSV metrics and checkpoints go to `results/<task>/<run>/`.

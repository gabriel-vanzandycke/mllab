# AGENTS.md

## Overview
`mllab`: experiment library providing the task-agnostic boilerplate (config loading, CLI, data loading, training loop, logging, checkpointing) built on PyTorch and PyTorch Lightning.
Consumer projects implement only task-specific code (configs, operations, models) and run it with `python -m mllab <config>`.

## Consumer project contract
```
<project>/
  configs/<task>.py   # experiment config (astconfig), one per experiment
  tasks/<task>.py     # task-specific operations (targets, losses, metrics, decoding)
  models/             # reusable backbones and layers (non-task-specific)
```
- Config = Python module parsed by `astconfig.Config`; CLI overrides via `--kwargs "k=v;..."` → `Config.update`.
- Required config globals: `subsets` (`{'train'|'val'|'test': {name: dataset}}`, `mlworkflow` datasets exposing `keys`/`query_item`),
  `operations` (ordered list of `Operation | None` producing a scalar `batch['loss']`), `optimizer`, `batch_size` (training; evaluation uses `1`).
  Optional: `num_workers`, `logger`, `epochs` (overridden by `--epochs` before evaluating dependent expressions), `scheduler`, `callbacks` (Lightning callbacks or `None` entries), `stages`.
  `stages` maps stage names to independent astconfig overrides. Omit it or use `{}` for a single fit.
  `operations` can also be an ordered dict: matching keys transfer parameterized modules' state (including buffers) strictly across stages.
- Bind arguments in the config with `functools.partial`. Lightning calls `configure_optimizers` to construct `optimizer(parameters)` and optionally `scheduler(optimizer)`.
  For Lightning options like `monitor`, use a scheduler dict with the factory under `scheduler`. Each stage gets a fresh Trainer and optimizer.
- `sys.path` includes CWD so `tasks.*`/`models.*` are importable from configs; `.env` loaded via `python-dotenv`; data files resolved by `mllab.utils.find`
  (CWD then `$DATA_PATH`).

## Core abstractions (`src/mllab/`)
- `operations.Operation` (`nn.Module`): abstract unit of computation; `forward(batch) -> None` mutates the `batch` dict in place.
  `scope: base.Scope` (IntFlag `TRAIN|VAL|TEST|PREDICT`, default `ALL`) gates execution. `None` entries are skipped.
- `base.PyConfigModule`: builds the model from `config.operations`, runs matching-scope ops sequentially per step, one dataloader per subset entry,
  logs `f"{subset_name}_{metric}"` per epoch for `metrics` (default `['loss']`; `batch['loss']` must be a scalar).
- `base.LazyBatch`: dict moving tensors to device only on access (avoids transfers for unread keys). `utils`: `TorchDataset`, `LazyList`, `GeneratorBackedCache`, `find`.
- `operations.*`: generic reusable ops (`Lambda`, `SumWeighted`, `ReduceLoss`, `ComputeLoss`, `MaskLoss`, normalization, augmentation, ...).
- `__main__.py`: CLI (`filename`, `--epochs`, `--kwargs`) → `Config` → `PyConfigModule` → `Trainer.fit` (CSV metrics and checkpoints in `results/<task>/<run>/<stage>/`; default stage: `main`).

## Rules
- No task-, dataset- or domain-specific code: it belongs to consumer projects.
- Keep the consumer contract (config globals, `Operation` API, CLI) backward compatible.
- New generic ops must be reusable by any task; document consumed/produced `batch` keys.
- Minimal diffs, max line length 200, `pytest` for tests.

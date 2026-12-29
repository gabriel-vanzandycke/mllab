#!/bin/env/python

import argparse
import datetime
import itertools
import os
import sys
from uuid import uuid4

import dotenv
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.profilers import PyTorchProfiler
import torch

from astconfig import Config
from mllab.utils import find
from mllab import PyConfigModule


if __name__ == "__main__":
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())

    dotenv.load_dotenv(override=True)
    print(sys.executable)

    parser = argparse.ArgumentParser(description="MLLab launches machine learning experiments with pytorch lightning", prog="mllab")
    parser.add_argument("filename")
    parser.add_argument("--epochs", type=int)
    parser.add_argument('--kwargs', nargs="*", action='append', default=[[]])
    parser.add_argument('--profile', nargs="?", const=10, default=None, type=int, help="Profile the code with N steps (default 10)")
    args = parser.parse_args()

    config = Config(find(args.filename))
    overrides = list(itertools.chain.from_iterable(args.kwargs))
    if args.epochs is not None and "epochs" in config:
        overrides.append(f"epochs={args.epochs}")  # Recompute dependent expressions such as T_max.
    config.update(";".join(overrides))

    processkey = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    project_name = os.path.splitext(os.path.basename(args.filename))[0]

    if args.profile:
        profile_folder = f"results/tensorboard/{project_name}_{processkey}"
        kwargs = dict(
            profiler = PyTorchProfiler(
                dirpath=profile_folder,
                filename=os.path.basename(args.filename),
                schedule=torch.profiler.schedule(wait=0, warmup=0, active=args.profile),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(dir_name=profile_folder)
            ),
            num_sanity_val_steps = 0,
            max_steps = args.profile,
        )
        config.update(num_workers=0)
    else:
        kwargs = {"benchmark": True}

    if "logger" in config:
        logger = config["logger"]
    else:
        job_id = os.environ.get("SLURM_JOB_ID")
        version = f"slurm-{job_id}-{processkey}" if job_id else f"{processkey}-{uuid4().hex[:8]}"
        if config.get("run_name"):
            version += f"-{config['run_name']}"
        logger = CSVLogger(save_dir="results", name=project_name, version=version)

    # Stages can share modules by reference, but use independent optimizers and logs.
    pretraining = config.pop("pretraining", None)
    if pretraining and not args.profile:
        pretrain_logger = CSVLogger(save_dir=logger.log_dir, name="pretraining", version="")
        pretrain_callbacks = [cb for cb in (pretraining.pop("callbacks", None) or ()) if cb is not None] or None
        Trainer(logger=pretrain_logger, max_epochs=pretraining["epochs"], callbacks=pretrain_callbacks, **kwargs).fit(PyConfigModule(pretraining))
    del pretraining

    callbacks = [cb for cb in (config.pop("callbacks", None) or ()) if cb is not None]
    if not args.profile and callbacks:
        kwargs["callbacks"] = callbacks

    trainer = Trainer(
        logger=logger,
        max_epochs=args.epochs if args.epochs is not None else config.get("epochs"),
        default_root_dir="results/checkpoints",
        **kwargs
    )
    trainer.fit(PyConfigModule(config))


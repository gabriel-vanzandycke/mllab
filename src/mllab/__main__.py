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

from astconfig import Config
from mllab.utils import find
from mllab import PyConfigModule, resolve_stages


if __name__ == "__main__":
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())

    dotenv.load_dotenv(override=True)
    print(sys.executable)

    parser = argparse.ArgumentParser(description="MLLab launches machine learning experiments with pytorch lightning", prog="mllab")
    parser.add_argument("filename")
    parser.add_argument("--epochs", type=int)
    parser.add_argument('--kwargs', nargs="*", action='append', default=[[]])
    args = parser.parse_args()

    config = Config(find(args.filename))
    overrides = list(itertools.chain.from_iterable(args.kwargs))
    if args.epochs is not None:
        overrides.append({"epochs": args.epochs})  # Recompute dependent expressions such as T_max.
    config.update(*overrides)

    processkey = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    project_name = os.path.splitext(os.path.basename(args.filename))[0]

    job_id = os.environ.get("SLURM_JOB_ID")
    version = f"slurm-{job_id}-{processkey}" if job_id else f"{processkey}-{uuid4().hex[:8]}"
    if config.get("run_name"):
        version += f"-{config['run_name']}"
    run_dir = os.path.join("results", project_name, version)

    weights = {}
    for name, stage in resolve_stages(config).items():
        ops = stage["operations"]
        named = {k: op for k, op in ops.items() if op is not None and next(op.parameters(), None) is not None} if isinstance(ops, dict) else {}
        for key in named.keys() & weights.keys():
            named[key].load_state_dict(weights.pop(key))
        callbacks = [cb for cb in (stage.pop("callbacks", None) or ()) if cb is not None]
        trainer = Trainer(
            logger=stage["logger"] if "logger" in stage else CSVLogger(save_dir=run_dir, name=name, version=""),
            max_epochs=stage.get("epochs"),
            callbacks=callbacks or None,
            default_root_dir="results/checkpoints",
            benchmark=True,
        )
        trainer.fit(PyConfigModule(stage))
        weights.update({key: op.state_dict() for key, op in named.items()})


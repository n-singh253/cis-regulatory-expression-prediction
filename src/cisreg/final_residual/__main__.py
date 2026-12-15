"""Run the final cross-fitted residual experiment."""

import argparse
import fcntl
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import Phase4Guard
from cisreg.data.phase10_inputs import sha
from cisreg.final_residual.baselines import Archives
from cisreg.final_tuning.__main__ import history
from cisreg.final_tuning.features import DATASETS, frozen_json


def initialize(root, out):
    config_file = root / "configs/final_residual.yaml"
    cfg = yaml.safe_load(config_file.read_text())
    if cfg["alpha"][0] != 0 or tuple(cfg["seeds"]) != (17, 42, 73):
        raise ValueError("The frozen zero correction and neural seeds are required")
    previous = root / "results/final_tuning"
    original = previous / "frozen_candidates.json"
    frozen_json(
        out / "protocol.json",
        {
            "configuration": cfg,
            "config_sha256": sha(config_file),
            "previous_protocol_sha256": sha(previous / "search_protocol.json"),
            "previous_registry_sha256": sha(original),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "versions": {
                p: version(p)
                for p in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "scanpy")
            },
        },
    )
    previous_config = yaml.safe_load((root / "configs/phase4.yaml").read_text())
    return cfg, previous_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("initialize", "baseline", "train", "finish", "report", "status")
    )
    parser.add_argument("dataset", nargs="?", choices=DATASETS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out = root / "results/final_residual"
    if args.stage == "status":
        for dataset in DATASETS:
            path = out / dataset
            prepared = len(list(path.glob("rna_predictions_*.joblib")))
            done = (path / "trained.json").exists()
            print(
                f"{dataset}: {prepared} RNA scopes, residual search "
                f"{'complete' if done else 'pending'}"
            )
        print(
            "Exploratory validation",
            "complete" if (out / "validation_complete.json").exists() else "pending",
        )
        return
    if args.stage in {"baseline", "train"} and args.dataset is None:
        parser.error(f"{args.stage} requires a dataset")
    out.mkdir(parents=True, exist_ok=True)
    cfg, ridge_cfg = initialize(root, out)
    guard = Phase4Guard(root)
    try:
        with threadpool_limits(limits=1):
            if args.stage == "initialize":
                history(root, out)
                return
            if args.stage in {"baseline", "train"}:
                with (out / f".{args.dataset}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if (out / "frozen_candidates.json").exists():
                        raise PermissionError("Residual candidates are already frozen")
                    archive = Archives(root, out, args.dataset, cfg)
                    archive.prepare(ridge_cfg)
                    if args.stage == "train":
                        from cisreg.final_residual.experiment import train

                        train(archive)
                return
            with (out / ".finish.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                history(root, out)
                if args.stage == "finish":
                    for dataset in DATASETS:
                        if not (out / dataset / "trained.json").exists():
                            main(["train", dataset, "--root", str(root)])
                from cisreg.final_residual.outputs import finish

                finish(root, out, cfg, evaluate=args.stage == "finish")
                history(root, out)
    finally:
        guard.close()


if __name__ == "__main__":
    main()

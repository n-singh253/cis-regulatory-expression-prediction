"""Run the isolated measured-expression tuning campaign."""

import argparse
import fcntl
import itertools
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import Phase4Guard
from cisreg.data.phase10_inputs import sha
from cisreg.final_tuning.features import DATASETS, Cohort, frozen_json, prepare, read_json


def protocol(root, out):
    paths = {
        k: root / "configs" / f"{name}.yaml"
        for k, name in (("search", "final_tuning"), ("ridge", "phase4"), ("links", "phase7"))
    }
    config = {k: yaml.safe_load(path.read_text()) for k, path in paths.items()}
    frozen_json(
        out / "search_protocol.json",
        {
            "config": config,
            "config_sha256": {k: sha(p) for k, p in paths.items()},
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version.split()[0],
            "versions": {
                p: version(p)
                for p in ("scikit-learn", "numpy", "scipy", "pandas", "torch", "scanpy", "anndata")
            },
        },
    )
    return config


def history(root, out):
    # Metadata for historical checkpoints and protected payloads, hashes only for the seal files.
    snapshot = {}
    for base in ("data/interim", "data/processed", "results", "reports", "posthoc"):
        for path in (root / base).rglob("*"):
            if out in path.parents or not path.is_file() or path.name == ".DS_Store":
                continue
            st = path.stat()
            snapshot[str(path.relative_to(root))] = [st.st_size, st.st_mtime_ns, st.st_ino]
    seals = {
        str(p.relative_to(root)): sha(p)
        for p in (root / "data/interim/phase14").glob("*seal*.json")
    }
    frozen_json(out / "historical_integrity.json", {"metadata": snapshot, "seal_sha256": seals})


def status(out):
    for dataset in DATASETS:
        folder = out / dataset
        ridge = (
            "complete"
            if (folder / "ridge_selected.joblib").is_file()
            else (f"{len(list(folder.glob('ridge_paths_*.joblib')))} cached scopes")
        )
        neural = "outside panel budget"
        if dataset != "panel":
            neural = (
                "complete"
                if (folder / "neural_selected.joblib").is_file()
                else (
                    f"{len(list(folder.glob('neural_trials/*/summary.joblib')))} completed designs"
                )
            )
        print(f"{dataset}: ridge {ridge}; neural {neural}")
    print(
        "Exploratory validation",
        "complete" if (out / "validation_complete.json").is_file() else "pending",
    )


def wait_for_jobs(process_ids):
    def command(pid):
        found = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False
        ).stdout.strip()
        return found if " -m cisreg.final_tuning " in found else ""

    waiting = {p: value for p in process_ids if (value := command(p))}
    if waiting:
        print(f"Waiting for {len(waiting)} running tuning jobs before resuming.", flush=True)
    while waiting:
        time.sleep(5)
        waiting = {p: value for p, value in waiting.items() if command(p) == value}


def finish(root, out, config, process_ids):
    with (out / ".finish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        wait_for_jobs(process_ids)
        from cisreg.final_tuning import neural, ridge
        from cisreg.final_tuning.outputs import run

        history(root, out)
        cfg = config["search"]
        for dataset in DATASETS:
            path = out / dataset
            if not (out / "frozen_candidates.json").exists():
                cohort = Cohort(root, out, dataset)
                initial = path / "folds.json"
                if not initial.exists():
                    prepare(cohort, cfg, config["ridge"], config["links"], "outer")
                folds = list(read_json(initial)["folds"])
                outer = [f"features_{k}.joblib" for k in [*folds, "final"]]
                inner = [
                    f"features_{'+'.join(pair)}.joblib" for pair in itertools.combinations(folds, 2)
                ]
                for stage, files in (("outer", outer), ("inner", inner)):
                    if not all((path / f).exists() for f in files):
                        prepare(cohort, cfg, config["ridge"], config["links"], stage)
            ridge.search(path, dataset, cfg)
            if dataset != "panel":
                neural.search(path, dataset, cfg)
        run(root, out, "evaluate", cfg)
        history(root, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "initialize",
            "outer",
            "inner",
            "ridge",
            "neural",
            "evaluate",
            "report",
            "finish",
            "status",
        ),
    )
    parser.add_argument("dataset", nargs="?", choices=DATASETS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--wait-for", nargs="+", type=int, default=[])
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out = root / "results/final_tuning"
    if args.stage == "status":
        status(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    config = protocol(root, out)
    cfg = config["search"]
    guard = Phase4Guard(root)
    try:
        with threadpool_limits(limits=1):
            if args.stage == "initialize":
                history(root, out)
            elif args.stage == "finish":
                finish(root, out, config, args.wait_for)
            elif args.stage in {"outer", "inner"}:
                if (out / "frozen_candidates.json").exists():
                    raise PermissionError("Selection already frozen")
                prepare(
                    Cohort(root, out, args.dataset),
                    cfg,
                    config["ridge"],
                    config["links"],
                    args.stage,
                )
            elif args.stage == "ridge":
                from cisreg.final_tuning.ridge import search

                search(out / args.dataset, args.dataset, cfg)
            elif args.stage == "neural":
                from cisreg.final_tuning.neural import search

                search(out / args.dataset, args.dataset, cfg)
            else:
                from cisreg.final_tuning.outputs import run

                with (out / ".finish.lock").open("a") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    history(root, out)
                    run(root, out, args.stage, cfg)
                    history(root, out)
    finally:
        guard.close()


if __name__ == "__main__":
    main()

"""Run independently scoped Workstream 8A measured-expression experiments."""

import argparse
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from cisreg.phase1 import write_json
from cisreg.phase12 import preservation

STAGES = ("ridge", "metacells", "panel", "human")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    root = Path.cwd()
    args = parser.parse_args()
    config = yaml.safe_load((root / "configs/phase13.yaml").read_text())
    before = historical_stats(root)
    for name in STAGES if args.stage == "all" else (args.stage,):
        work = root / "data/interim/phase13" / name
        out = root / "results/phase13" / name
        for path in (work, out):
            path.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=4):
            if name == "human":
                from cisreg.phase13_human import run

                run(root, work, out, config)
            else:
                from cisreg.phase13_mouse import run

                run(root, work, out, config, name)
        if before != historical_stats(root):
            raise ValueError("Historical file metadata changed")
        write_json(
            out / "stage_complete.json",
            dict(
                stage=name,
                historical_files=len(before),
                config=config,
                protected_test_measurements_read=0,
            ),
        )


def historical_stats(root):
    record = {
        key: value for key, value in preservation(root).items() if "phase13" not in Path(key).parts
    }
    for directory in (
        root / "results/phase12",
        root / "data/interim/phase12",
        root / "reports/interim/phase12",
    ):
        for file in directory.rglob("*"):
            if file.is_file():
                stat = file.stat()
                record[str(file.relative_to(root))] = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    return record


if __name__ == "__main__":
    main()

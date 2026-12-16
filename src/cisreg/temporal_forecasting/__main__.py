"""Command-line entry point for temporal forecasting."""

import argparse
from pathlib import Path

import yaml

from .data import prepare
from .experiment import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report", "audit"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/temporal_forecasting.yaml"))
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    protocol = root / args.config
    cfg = yaml.safe_load(protocol.read_text())
    if args.command == "prepare":
        prepare(root, cfg)
    elif args.command == "run":
        execute(root, cfg, protocol, primary_only=args.primary_only)
    elif args.command == "report":
        from .report import report

        report(root, cfg)
    else:
        from .audit import audit

        audit(root, cfg, protocol)


if __name__ == "__main__":
    main()

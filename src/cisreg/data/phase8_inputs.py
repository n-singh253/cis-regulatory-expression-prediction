"""Use the verified Phase 7 features and prespecified structured controls."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cisreg.data.phase7_inputs import LinkReadGuard
from cisreg.phase1 import artifacts_valid

REGULATORY = {
    "S0": (False, None, False),
    "S1": (True, None, False),
    "S2": (False, "aggregate", False),
    "S3": (True, "aggregate", False),
    "S4": (True, "aggregate", True),
    "S5": (True, "peaks", True),
}
INFERENCE = {
    "S4-no-ATAC": (False, False),
    "S4-no-promoter": (False, True),
    "S4-no-distal": (True, False),
}
MATCH = {
    "S0": "RNA",
    "S1": "P",
    "S2": "D-aggregate",
    "S3": "PD-aggregate",
    "S4": "PD-aggregate",
    "S5": "PD-revised",
}


class StructuredReadGuard(LinkReadGuard):
    def audit(self, event, args):
        super().audit(event, args)
        if (
            not self.active
            or self.training_frozen
            or event != "open"
            or not isinstance(args[0], (str, bytes))
        ):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if (
            path.is_relative_to(self.root / "data/interim/mouse_skin/phase7")
            and ("validation" in path.name or path.name == "validation_predictions.parquet")
            or path.is_relative_to(self.root / "results/phase7")
            and (
                "figures" in path.parts
                or path.name
                in {
                    "per_gene_seed_metrics.csv",
                    "per_run_comparison.csv",
                    "aggregate_comparison.csv",
                    "control_comparison.csv",
                    "phase4_reference_per_gene.csv",
                    "phase6_reference_per_gene.csv",
                    "gene_comparison.csv",
                }
            )
        ):
            self.blocked.append(str(path))
            raise PermissionError("Historical Phase 7 validation requires the Phase 8 freeze")


class RegulatoryArchive:
    def __init__(self, root, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Invalid Phase 7 run name")
        self.root = root
        self.data = root / "data/interim/mouse_skin/phase7" / name
        self.result = root / "results/phase7" / name
        self.manifest = self.load(self.result / "experiment_manifest.json")
        audit = self.load(self.result / "validation_checks.json")
        if self.manifest["status"] != "actual_data_executed" or audit["status"] != "passed":
            raise ValueError("Phase 7 needs a verified actual-data result")
        self.used = {}
        files = [
            self.result / "experiment_config.json",
            self.data / "training_choices_freeze.json",
            self.data / "selected_links.json",
            self.data / "fitting_membership.csv",
            self.data / "training_permutations.parquet",
        ]
        self.require(*files)
        self.protocol = self.load(files[0])
        self.config = self.protocol["config"]
        self.freeze = self.load(files[1])
        self.links = self.load(files[2])
        if not artifacts_valid(root, self.protocol["code"]):
            raise ValueError("Phase 7 feature source changed since evaluation")
        self.used.update(self.protocol["code"])
        expected = [
            self.data / "validation_designs.npz",
            self.data / "validation_permutations.parquet",
            self.data / "validation_predictions.parquet",
            self.data / "ridge_validation_predictions.parquet",
            self.result / "tables/per_gene_seed_metrics.csv",
            self.result / "tables/phase4_reference_per_gene.csv",
        ]
        if any(
            not p.is_file() or str(p.relative_to(root)) not in self.manifest["artifacts"]
            for p in expected
        ):
            raise FileNotFoundError("Missing recorded Phase 7 validation inputs")

    @staticmethod
    def load(path):
        return json.loads(path.read_text())

    def require(self, *paths):
        checks = {
            str(p.relative_to(self.root)): self.manifest["artifacts"][str(p.relative_to(self.root))]
            for p in paths
        }
        if not artifacts_valid(self.root, checks):
            raise ValueError("A recorded Phase 7 input changed")
        self.used.update(checks)

    def check_training(self, sha, paths):
        saved = self.load(paths["data"] / "selected_links.json")
        if self.freeze["train_sha256"] != sha or self.links != saved:
            raise ValueError("Phase 8 fitting measurements or links differ from Phase 7")
        for name in ["fitting_membership.csv", "training_permutations.parquet"]:
            if (self.data / name).read_bytes() == (paths["data"] / name).read_bytes():
                continue
            if name.endswith("parquet"):
                pd.testing.assert_frame_equal(
                    pd.read_parquet(self.data / name), pd.read_parquet(paths["data"] / name)
                )
            else:
                raise ValueError("Phase 7 training memberships changed")


def registry(config):
    result = {}
    for family, (p, d, gate) in REGULATORY.items():
        spec = {
            "family": family,
            "promoter": p,
            "distal": d,
            "gated": gate,
            "control": "none",
            "control_seed": -1,
        }
        result[family] = spec
        if family in {"S1", "S2", "S3", "S4"}:
            result[f"{family}-depth"] = spec | {"control": "depth"}
            for seed in config["controls"]["permutation_seeds"]:
                result[f"{family}-permuted-{seed}"] = spec | {
                    "control": "permuted",
                    "control_seed": seed,
                }
        if family in {"S2", "S3", "S4"}:
            for seed in config["controls"]["random_peak_seeds"]:
                result[f"{family}-random-{seed}"] = spec | {
                    "control": "random",
                    "control_seed": seed,
                }
    return result


def read_sources(path):
    table = pd.read_parquet(path)
    result = {}
    for key, frame in table.groupby(["fold", "block", "seed"], sort=False):
        ids = pd.Index(frame.cell_id)
        source = ids.get_indexer(frame.source_cell_id)
        if not np.array_equal(np.sort(source), np.arange(len(ids))) or not np.array_equal(
            frame.rna_state, frame.rna_state.to_numpy()[source]
        ):
            raise ValueError("Permutation crossed states or block")
        result[key] = (ids.to_numpy(dtype=str), source)
    return result


def input_block(spec, inputs, sources, ids):
    rna = inputs["RNA"]
    arrays = [rna]
    control, seed = spec["control"], spec["control_seed"]
    if spec["promoter"]:
        p = inputs["P"][:, 30:31]
        if control == "depth":
            p = inputs["RNA-depth"][:, 32:33]
        elif control == "permuted":
            ordered, positions = sources[seed]
            np.testing.assert_array_equal(ids, ordered)
            p = p[positions]
        arrays.append(p)
    if spec["distal"]:
        if control == "depth":
            index = 30 if spec["promoter"] else 33
            d = inputs["RNA-depth"][:, index : index + 1]
        elif control in {"random", "permuted"}:
            d = inputs[f"D-aggregate-{control}-{seed}"][:, 30:]
        else:
            name = "D-aggregate" if spec["distal"] == "aggregate" else "D-revised"
            d = inputs[name][:, 30:]
        arrays.append(d)
    return np.column_stack(arrays)


def specs_by_gene(base, genes):
    result = {gene: {} for gene in genes}
    for (name, gene), shape in base.items():
        result[gene][name] = shape
    return result


def training_designs(base, outer, rna, models, paths):
    source = read_sources(paths["data"] / "training_permutations.parquet")
    blocks = [*outer, (np.arange(len(rna.ids)), np.array([], dtype=int))]
    by_gene = specs_by_gene(base, rna.targets)
    results = {}
    for name, spec in models.items():
        for gene, columns in by_gene.items():
            split = []
            for i, (fit, query) in enumerate(blocks):
                fold = i if i < len(outer) else -1
                matrices = []
                for j, (label, rows) in enumerate([("fit", fit), ("query", query)]):
                    visible = {k: v[i][j] for k, v in columns.items()}
                    permutations = {
                        key[2]: v for key, v in source.items() if key[:2] == (fold, label)
                    }
                    # The empty query is never scored or permuted.
                    matrix = (
                        input_block(spec, visible, permutations, rna.ids[rows])
                        if len(rows)
                        else None
                    )
                    matrices.append(matrix)
                split.append(tuple(matrices))
            results[name, gene] = split
    return results


def validation_designs(base, genes, ids, models, paths):
    source = read_sources(paths["data"] / "validation_permutations.parquet")
    permutations = {key[2]: value for key, value in source.items()}
    return {
        (name, gene): input_block(spec, matrices, permutations, ids)
        for gene, matrices in specs_by_gene(base, genes).items()
        for name, spec in models.items()
    }

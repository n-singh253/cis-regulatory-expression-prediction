"""Cross-fit frozen RNA models without reusing targets across scope boundaries."""

import itertools
import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from cisreg.data.phase10_inputs import sha
from cisreg.features.phase4_rna import RNAContext
from cisreg.final_tuning import neural, ridge
from cisreg.final_tuning.features import Cohort, dump, frozen_json, read_json


def block_name(excluded):
    return "+".join(sorted(excluded)) or "final"


class Archives:
    def __init__(self, root, out, dataset, cfg):
        self.root, self.out, self.dataset, self.cfg = root, out, dataset, cfg
        self.path = out / dataset
        self.path.mkdir(parents=True, exist_ok=True)
        self.archive = root / "results/final_tuning"
        registry = read_json(self.archive / "frozen_candidates.json")
        self.digests = registry["input_files"]
        self.roster = read_json(self.checked("folds.json"))
        self.folds = tuple(self.roster["folds"])
        self.genes = self.roster["genes"]
        self.settings = cfg["baselines"][dataset]
        state = registry["candidates"][dataset]
        if state["genes"] != self.genes:
            raise ValueError("Frozen target panel changed")
        self.settings = self.settings | {"parameters": state["ridge"][self.settings["ridge"]]}
        if "mlp" in self.settings:
            self.settings["neural"] = state["neural"][self.settings["mlp"]]
        self.kinds = tuple(k for k in ("ridge", "mlp") if k in self.settings)
        self.block = lru_cache(maxsize=18)(self.block)
        self.forecasts = lru_cache(maxsize=48)(self.forecasts)
        self.fold_ids = {f: set(ids) for f, ids in self.roster["folds"].items()}
        self.all_ids = set().union(*self.fold_ids.values())
        frozen_json(
            self.path / "rna_baselines.json",
            {
                "settings": self.settings,
                "targets": self.genes,
                "previous_registry_sha256": sha(self.archive / "frozen_candidates.json"),
            },
        )
        frozen_json(self.path / "folds.json", self.roster)

    def checked(self, name):
        file = self.archive / self.dataset / name
        if sha(file) != self.digests[f"{self.dataset}/{name}"]:
            raise ValueError(f"Previous training artifact changed: {file}")
        return file

    def block(self, exclude):
        key = block_name(exclude)
        path = (
            self.path / f"rna_features_{key}.joblib"
            if len(exclude) == 3
            else self.checked(f"features_{key}.joblib")
        )
        block = joblib.load(path)
        np.testing.assert_array_equal(sorted(block["held"]), sorted(exclude))
        expected_fit = self.all_ids.difference(*(self.fold_ids[f] for f in exclude))
        if set(block["fit"]["ids"]) != expected_fit or set(self.genes) & set(block["rna_features"]):
            raise ValueError(f"Invalid training preprocessing scope: {exclude}")
        if self.dataset == "human":
            if set(block["fit"]["donors"]) != set(self.folds) - set(exclude):
                raise ValueError("Human baseline crossed donor boundaries")
        for fold in exclude:
            side = block["held"][fold]
            np.testing.assert_array_equal(side["ids"], self.roster["folds"][fold])
            if self.dataset == "human" and set(side["donors"]) != {fold}:
                raise ValueError("Human query includes more than its held donor")
        for side in [block["fit"], *block["held"].values()]:
            for source in side.get("permutations", {}).values():
                np.testing.assert_array_equal(np.sort(source), np.arange(len(side["ids"])))
                np.testing.assert_array_equal(side["strata"], side["strata"][source])
                np.testing.assert_array_equal(side["donors"], side["donors"][source])
        return block

    def triple_projections(self, ridge_config):
        triples = [
            f
            for f in itertools.combinations(self.folds, 3)
            if not (self.path / f"rna_features_{block_name(f)}.joblib").exists()
        ]
        if not triples:
            return
        cohort = Cohort(self.root, self.out, self.dataset)
        rows = cohort.rows("train")
        if set(rows.ids) != self.all_ids:
            raise ValueError("Baseline training rows differ from previous tuning")
        mapping = {cell: idx for idx, cell in enumerate(rows.ids)}
        group = cohort.groups(rows)
        for held_names in triples:
            start = time.perf_counter()
            sides = {
                f: rows.subset(np.array([mapping[c] for c in self.roster["folds"][f]]))
                for f in held_names
            }
            fit = rows.subset(~np.isin(group, held_names))
            settings = ridge_config["rna"]
            pca = RNAContext(settings["n_hvg"], settings["n_components"], self.cfg["seed"]).fit(
                fit.rna, cohort.genes, cohort.targets, fit.ids
            )
            learned = pca.model_.feature_ids_[pca.model_.hvg_mask_].tolist()
            if set(learned) & set(cohort.targets):
                raise ValueError("Target panel entered triple-scope RNA preprocessing")

            def design(data, model=pca):
                return dict(
                    ids=data.ids,
                    labels=data.labels,
                    donors=data.donors,
                    y=data.y,
                    depth=data.depth.astype(np.float32),
                    rna=model.transform(data.rna, cohort.genes),
                )

            output = {
                "fit": design(fit),
                "held": {f: design(r) for f, r in sides.items()},
                "rna_features": learned,
                "held_groups": list(held_names),
                "fit_groups": sorted(set(self.folds) - set(held_names)),
                "seconds": time.perf_counter() - start,
            }
            dump(self.path / f"rna_features_{block_name(held_names)}.joblib", output)

    def fit_rna(self, train, kind):
        if kind == "ridge":
            penalties = [tuple(row) for row in self.settings["parameters"]]
            return ridge.refit(train, "depth", "depth", penalties)
        config = self.settings["neural"]
        return {
            seed: neural.fit(
                train,
                None,
                self.settings["neural_mode"],
                "depth",
                config["fit"],
                seed,
                config["refit_epochs"][str(seed)],
                keep=True,
                schedule_epochs=config["fit"]["epochs"],
            )["checkpoint"]
            for seed in self.cfg["seeds"]
        }

    @staticmethod
    def predict(state, side, kind):
        if kind == "ridge":
            return ridge.predict(state, side, "depth", "depth")
        return np.mean([neural.predict(checkpoint, side) for checkpoint in state.values()], axis=0)

    def prepare(self, ridge_config):
        self.triple_projections(ridge_config)
        neural.torch.set_num_threads(1)
        for count in range(4):
            for excluded in itertools.combinations(self.folds, count):
                key = block_name(excluded)
                file = self.path / f"rna_predictions_{key}.joblib"
                if file.exists():
                    continue
                start = time.perf_counter()
                block = self.block(excluded)
                train = block["fit"]
                forecasts, checkpoints = {}, {}
                for kind in self.kinds:
                    state = self.fit_rna(train, kind)
                    forecasts[kind] = {
                        f: self.predict(state, side, kind) for f, side in block["held"].items()
                    }
                    if count < 2:
                        forecasts[kind]["in_sample"] = self.predict(state, train, kind)
                    if not count:
                        checkpoints[kind] = state
                dump(
                    file,
                    dict(
                        fit_ids=train["ids"],
                        fit_groups=block["fit_groups"],
                        held_ids={f: x["ids"] for f, x in block["held"].items()},
                        predictions=forecasts,
                        checkpoints=checkpoints,
                        seconds=time.perf_counter() - start,
                    ),
                )
                print(f"{self.dataset} {key}: frozen RNA fits complete", flush=True)

    def forecasts(self, excluded):
        return joblib.load(self.path / f"rna_predictions_{block_name(excluded)}.joblib")

    def residuals(self, excluded, kind):
        fit = self.block(excluded)["fit"]
        index = pd.Index(fit["ids"])
        predicted = np.full_like(fit["y"], np.nan)
        row_count = np.zeros(len(fit["y"]), dtype=int)
        checks = []
        for fold in self.folds:
            if fold in excluded:
                continue
            higher = tuple(sorted((*excluded, fold)))
            source = self.forecasts(higher)
            ids = source["held_ids"][fold]
            rows = index.get_indexer(ids)
            if (rows < 0).any() or set(ids) & set(source["fit_ids"]):
                raise ValueError("RNA cross-fit prediction leaks its response")
            expected = set(self.folds) - set(higher)
            if set(source["fit_groups"]) != expected or set(source["fit_ids"]) != set().union(
                *(self.fold_ids[k] for k in expected)
            ):
                raise ValueError("RNA cross-fit training complement mismatches")
            predicted[rows] = source["predictions"][kind][fold]
            row_count[rows] += 1
            checks.append({"held": fold, "fit_groups": sorted(expected), "rows": len(rows)})
        if (row_count != 1).any() or not np.isfinite(predicted).all():
            raise ValueError("Missing or duplicate residual targets")
        return fit["y"] - predicted, checks

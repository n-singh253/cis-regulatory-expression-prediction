"""Refit Phase 4 feature definitions and verify the historical comparison inputs."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cisreg.analysis.phase4_genomics import cis_mapping, parse_peaks
from cisreg.analysis.phase4_learning import design, variants
from cisreg.data.phase4_inputs import PairedMeasurements, Phase4Guard
from cisreg.features.phase4_atac import ATACEngine, CisEngine
from cisreg.features.phase4_rna import RNAEngine, context_log, measured_outcomes
from cisreg.phase1 import artifacts_valid, write_json

MATCHED = {
    "MLP-R0": "R0",
    "MLP-R1": "R1",
    "MLP-R2": "R2-aggregate",
    "MLP-R3": "R3-promoter_distal",
}
GENES = ("Hoxc13", "Krt35", "Lef1", "Dlx3", "Dsp", "Pawr", "Trps1", "Ammecr1", "Slc7a8", "Kcnh1")
PHASE4_DATA = "data/interim/mouse_skin/phase4"
PHASE4_TABLES = "results/phase4/tables"


class ReadGuard(Phase4Guard):
    """Also enforce the new freeze for previously saved validation artifacts."""

    def __init__(self, root):
        self.phase4 = root / PHASE4_DATA
        self.tables = root / PHASE4_TABLES
        self.training_frozen = False
        super().__init__(root)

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
        if (path.parent == self.phase4 and path.name.startswith("validation")) or (
            path.parent == self.tables
            and path.name
            in {"per_gene_metrics.csv", "aggregate_metrics.csv", "negative_control_summary.csv"}
        ):
            self.blocked.append(str(path))
            raise PermissionError("Validation references require the Phase 6 training freeze")


class Phase4Archive:
    def __init__(self, root):
        self.root = root
        self.data = root / PHASE4_DATA
        self.tables = root / PHASE4_TABLES
        completion = json.loads((self.data / "completion.json").read_text())
        self.manifest = json.loads((self.data / "experiment_manifest.json").read_text())
        if completion["fingerprint"] != self.manifest["fingerprint"]:
            raise ValueError("Phase 4 completion/manifest mismatch")
        validation_record = root / "results/phase4/metrics/phase4_validation.json"
        validated = json.loads(validation_record.read_text())
        if validated["status"] != "passed" or validated["fingerprint"] != completion["fingerprint"]:
            raise ValueError("Phase 4 reference has no matching passing validation record")
        self.config = self.manifest["config"]
        self.recorded = completion["artifacts"]
        self.verified = {}
        self.require(self.data / "experiment_manifest.json", root / "configs/phase4.yaml")
        code = {p: v for p, v in self.manifest["code"].items() if p.startswith("src/")}
        if not artifacts_valid(root, code):
            raise ValueError("Phase 4 feature implementation has changed since the reference run")
        self.verified.update(code)
        metadata = {p: v for p, v in self.manifest["inputs"].items() if not p.endswith(".h5ad")}
        if not artifacts_valid(root, metadata):
            raise ValueError("Phase 4 split, gene, or fold metadata changed")
        self.verified.update(metadata)
        # These files contain an all-cell matrix. Verify its size and hash only the
        # permitted slices during the run, avoiding whole-file measurement reads.
        for p, v in self.manifest["inputs"].items():
            if p.endswith(".h5ad") and (root / p).stat().st_size != v["bytes"]:
                raise ValueError(f"Phase 4 measurement file size changed: {p}")
        required = [
            self.data / "training_identity.npz",
            self.data / "CV_membership.csv",
            self.data / "validation_identity.npz",
            self.data / "validation_features.npz",
            self.data / "validation_predictions.parquet",
            self.tables / "per_gene_metrics.csv",
        ]
        required += [
            self.data / "models" / f"{model}__-1__{gene}.npz"
            for model in MATCHED.values()
            for gene in GENES
        ]
        for path in required:
            if not path.is_file() or str(path.relative_to(root)) not in self.recorded:
                raise FileNotFoundError(f"Required Phase 4 artifact unavailable: {path}")

    def require(self, *paths):
        for path in paths:
            rel = str(path.relative_to(self.root))
            if rel in self.verified:
                continue
            record = self.recorded.get(rel) or self.manifest["code"].get(rel)
            if record is None or not artifacts_valid(self.root, {rel: record}):
                raise ValueError(f"Phase 4 artifact failed its historical checksum: {rel}")
            self.verified[rel] = record

    def load(self, relative):
        path = self.data / relative
        self.require(path)
        return np.load(path, allow_pickle=False)

    def selections(self, model):
        path = self.data / "selections" / f"{model}__-1.json"
        self.require(path)
        return {item["gene_id"]: item for item in json.loads(path.read_text())}

    def mapping(self, reader, training_atac):
        sizes = self.data / "annotations/mm10.chrom.sizes"
        audit = self.data / "annotations/annotation_audit.json"
        tss = self.tables / "gene_TSS_annotation.csv"
        pairs = self.tables / "peak_gene_mapping.csv"
        self.require(sizes, audit, tss, pairs)
        observed = json.loads(audit.read_text())
        if observed["status"] != "completed" or observed["unchanged_BED_matches"] != len(
            reader.peaks
        ):
            raise ValueError("Phase 4 mm10 peak-coordinate check did not pass")
        chrom_sizes = dict(
            pd.read_csv(sizes, sep="\t", header=None).itertuples(index=False, name=None)
        )
        frame = parse_peaks(reader.peaks)
        mapping, _, regenerated = cis_mapping(
            frame, pd.read_csv(tss), reader.targets, chrom_sizes, self.config["cis"]
        )
        pd.testing.assert_frame_equal(regenerated, pd.read_csv(pairs), check_dtype=False)
        if set(mapping) != set(reader.targets):
            raise ValueError("Missing cis mapping for frozen target panel")
        return CisEngine(training_atac, reader.peaks, frame, mapping, self.config, RNAEngine.key)


def check_cohort(reader, partition):
    ids = reader.selected_ids(partition)
    if len(ids) != {"train": 3083, "validation": 660}[partition]:
        raise ValueError(f"Unexpected frozen {partition} cohort size")
    if tuple(reader.targets) != GENES:
        raise ValueError("Frozen ten-gene target panel or order changed")
    return ids


def measurements(reader, archive, partition):
    ids = check_cohort(reader, partition)
    purpose = "fit" if partition == "train" else "frozen_validation"
    counts, access = reader.read(ids, purpose=purpose)
    _, keep, eligible = context_log(counts, reader.genes, reader.targets)
    name = "training" if partition == "train" else partition
    ids, counts, access = ids[eligible], counts[eligible], access[eligible]
    y = measured_outcomes(counts, reader.genes, reader.targets)
    with archive.load(f"{name}_identity.npz") as old:
        np.testing.assert_array_equal(ids, old["ids"])
        np.testing.assert_array_equal(reader.targets, old["genes"])
        np.testing.assert_array_equal(y, old["y"])
        if partition == "train":
            np.testing.assert_array_equal(keep, old["context_keep"])
    if not eligible.all() or keep.sum() != len(reader.genes) - len(GENES):
        raise ValueError("Unexpected eligibility or RNA context exclusion")
    # Bind the actual permitted inputs, including feature order and paired alignment.
    hashes = {}
    for name, matrix, features in [
        ("RNA_counts", counts, reader.genes),
        ("ATAC_counts", access, reader.peaks),
    ]:
        digest = hashlib.sha256("\n".join(features).encode())
        digest.update("\n".join(ids).encode())
        for values in [matrix.indptr, matrix.indices, matrix.data]:
            digest.update(values.dtype.str.encode())
            digest.update(values.tobytes())
        hashes[name] = digest.hexdigest()
    return ids, counts, access, y, hashes


def prepare_training(reader: PairedMeasurements, archive, paths):
    ids, counts, access, y, hashes = measurements(reader, archive, "train")
    config = archive.config
    folds = (
        pd.read_csv(
            reader.root / "data/interim/mouse_skin/phase2b/reference_folds.csv", index_col="cell_id"
        )
        .loc[ids, "reference_fold"]
        .to_numpy(dtype=int)
    )
    labels = reader.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    path = archive.data / "CV_membership.csv"
    archive.require(path)
    membership = pd.DataFrame({"cell_id": ids, "fold": folds, "cell_type": labels})
    pd.testing.assert_frame_equal(membership, pd.read_csv(path))
    membership.to_csv(paths["data"] / "CV_membership.csv", index=False)
    if set(folds) != set(range(config["main_folds"])):
        raise ValueError("Unexpected Phase 4 fold membership")
    prep = paths["preprocessing"]
    rna = RNAEngine(counts, reader.genes, reader.targets, ids, labels, y, config, prep, folds)
    atac = ATACEngine(access, reader.peaks, ids, config, prep, RNAEngine.key)
    cis = archive.mapping(reader, access)
    return rna, atac, cis, hashes


def training_designs(rna, atac, cis, archive, paths):
    """Generate fold-local features, independently refitting every historical PCA/LSI and rank."""
    prep = paths["preprocessing"]
    rows = np.arange(len(rna.ids))
    outer = rna.splits(rows, rna.config["main_folds"])
    designs = {(model, gene): [] for model in MATCHED for gene in rna.targets}
    phase4 = {v.model: v for v in variants(rna.config) if v.model in MATCHED.values()}
    selections = {model: archive.selections(phase4_name) for model, phase4_name in MATCHED.items()}
    provenance = []
    for fold, (fit, query) in enumerate([*outer, (rows, np.array([], dtype=int))]):
        final = fold == len(outer)
        logging.info(
            "Refitting feature preprocessing for %s",
            "all training cells" if final else f"training fold {fold}",
        )
        rna_model, scores, _ = rna.context(fit)
        atac_model, _ = atac.context(fit)
        scope = rna.key(fit)
        with archive.load(f"preprocessing/rna_context_{scope}.npz") as old:
            np.testing.assert_array_equal(old["fit_ids"], rna.ids[fit])
            np.testing.assert_array_equal(old["keep"], rna.keep)
            np.testing.assert_array_equal(old["hvg_mask"], rna_model.hvg_mask_)
            np.testing.assert_allclose(old["scores"], scores, atol=2e-5, rtol=2e-5)
        with archive.load(f"preprocessing/atac_lsi_{scope}.npz") as old:
            np.testing.assert_array_equal(old["fit_ids"], rna.ids[fit])
            np.testing.assert_array_equal(old["idf"], atac_model.idf_)
            np.testing.assert_allclose(
                old["components"], atac_model.svd_.components_, atol=2e-6, rtol=2e-5
            )
        nuisance_folds = rna.config["main_folds" if final else "inner_folds"]
        residual = rna.y[fit] - rna.oof(fit, nuisance_folds)
        residual_file = "rna_residuals.npz" if final else f"preprocessing/residual_scope_{fold}.npz"
        with archive.load(residual_file) as old:
            np.testing.assert_array_equal(old["ids" if final else "fit_ids"], rna.ids[fit])
            if not final:
                np.testing.assert_array_equal(old["query_ids"], rna.ids[query])
            np.testing.assert_allclose(
                old["OOF_residual" if final else "residual"], residual, atol=2e-6, rtol=2e-6
            )
        for model, ridge_name in MATCHED.items():
            for j, gene in enumerate(rna.targets):
                x, all_x, spec, _ = design(phase4[ridge_name], fit, j, residual, rna, atac, cis)
                saved = selections[model][gene]
                if final:
                    expected = saved["final_spec"]
                else:
                    historical_fold = saved["folds"][fold]
                    if historical_fold["fit_scope"] != scope:
                        raise ValueError("Historical ridge fitting scope differs")
                    np.testing.assert_array_equal(historical_fold["query_ids"], rna.ids[query])
                    expected = historical_fold["spec"]
                if spec is not None:
                    for role in ["promoter", "distal", "individual_promoter", "fit_scope"]:
                        if spec[role] != expected[role]:
                            raise ValueError(
                                f"Historical feature selection differs: {model} {gene}"
                            )
                elif expected is not None:
                    raise ValueError(f"Unexpected historical feature specification: {model} {gene}")
                if not np.isfinite(all_x).all():
                    raise ValueError(f"Nonfinite design for {model} {gene}")
                provenance.append(
                    {
                        "model": model,
                        "gene_id": gene,
                        "fold": -1 if final else fold,
                        "fit_scope": scope,
                        "n_features": x.shape[1],
                        "cis": spec,
                    }
                )
                designs[model, gene].append((x, all_x[query]))
    write_json(paths["data"] / "feature_provenance.json", provenance)
    write_json(prep / "rna_fitting_ledger.json", rna.ledger)
    write_json(prep / "atac_fitting_ledger.json", atac.ledger)
    return outer, designs, provenance


def validation_designs(reader, archive, rna, atac, cis, provenance):
    ids, counts, access, y, hashes = measurements(reader, archive, "validation")
    rows = np.arange(len(rna.ids))
    log, keep, _ = context_log(counts, reader.genes, reader.targets)
    pcs = rna.context(rows)[0].transform(log, reader.genes[keep], state="log_normalized")
    lsi = atac.context(rows)[0].transform(access, reader.peaks, state="count_like")
    with archive.load("validation_features.npz") as old:
        np.testing.assert_allclose(pcs, old["rna_pcs"], atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(lsi, old["atac_lsi"], atol=2e-6, rtol=2e-5)
    designs = {}
    roles = {"MLP-R2": "P", "MLP-R3": "PD"}
    for row in provenance:
        if row["fold"] != -1:
            continue
        model, gene = row["model"], row["gene_id"]
        if model in roles:
            extra = cis.build(row["cis"], roles[model], counts=access)
        elif model == "MLP-R1":
            extra = lsi
        else:
            extra = np.empty((len(ids), 0))
        designs[model, gene] = np.column_stack([pcs.astype(float), extra])
    return ids, y, designs, hashes

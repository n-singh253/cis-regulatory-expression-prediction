"""Compare recovered integer counts and apply the unchanged historical kinetic gate."""

import json
import re

import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import read_elem, sparse_dataset
from scipy.stats import spearmanr

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase5a_inputs import SplicingInputs
from cisreg.data.phase11_bam import SUFFIX, file_digest
from cisreg.phase1 import write_json
from cisreg.phase5a import velocity_stage


class RecountInputs(SplicingInputs):
    """Reuse the Phase 5A measurement gate with the new accession-indexed source."""

    def __init__(self, root, path, partition="train"):
        self.root = root
        self.path = path
        self.paired = PairedMeasurements(root)
        with h5py.File(path, "r") as h5:
            obs = h5["obs"]
            identifiers = read_elem(obs[obs.attrs["_index"]]).astype(str)
            self.var = read_elem(h5["var"])
        # The generic velocyto output appends "x" when formatting each supplied CB.
        self.ids = pd.Index(
            [name.split(":", 1)[-1].removesuffix("x") + SUFFIX for name in identifiers]
        )
        if not self.ids.is_unique or not self.ids.isin(self.paired.selected_ids(partition)).all():
            raise PermissionError("Recount archive includes cells outside its frozen cohort")
        gene_names = self.var.Gene.astype(str).to_numpy()
        self.genes = pd.Index(
            [
                gene
                if (gene in self.paired.targets and np.sum(gene_names == gene) == 1)
                else accession
                for gene, accession in zip(gene_names, self.var.index, strict=True)
            ]
        )
        if not self.genes.is_unique:
            raise ValueError("Accessions and target gene names must be unique")
        self.frozen = False
        self.log = []


def compare_counts(reader, paths):
    old = SplicingInputs(reader.root, reader.root / "data/raw/mouse_skin/phase5a")
    cells = reader.selected_ids("train")
    shared = cells.intersection(old.selected_ids("train"), sort=False)
    raw = reader.read(cells, purpose="fit")
    if not len(shared):
        raise ValueError("There are no training cells to validate against Phase 5A")
    old_counts = old.read(shared, purpose="fit")
    indexed_new = pd.Index([re.sub(r"\.\d+$", "", str(v)) for v in reader.var.index])
    indexed_old = pd.Index([re.sub(r"\.\d+$", "", str(v)) for v in old.var.Accession])
    genes = indexed_new[indexed_new.isin(indexed_old)]
    if not indexed_new.is_unique or not indexed_old.is_unique:
        raise ValueError("Ambiguous Ensembl accession among count matrices")
    all_rows = cells.get_indexer(shared)
    new_columns, old_columns = indexed_new.get_indexer(genes), indexed_old.get_indexer(genes)
    matched_new = tuple(layer[all_rows][:, new_columns] for layer in raw)
    matched_old = tuple(layer[:, old_columns] for layer in old_counts)
    shared_detection = []
    for source, layers in (("recount", matched_new), ("ocelli", matched_old)):
        spliced, unspliced = (layer > 0 for layer in layers)
        for layer, detected in (
            ("spliced", spliced),
            ("unspliced", unspliced),
            ("joint", spliced.multiply(unspliced)),
        ):
            shared_detection.append(
                {
                    "source": source,
                    "layer": layer,
                    "matched_cells": len(shared),
                    "matched_genes": len(genes),
                    "detected_cell_gene_entries": detected.nnz,
                    "detected_genes": np.count_nonzero(detected.getnnz(axis=0)),
                    "detected_cells": np.count_nonzero(detected.getnnz(axis=1)),
                    "median_detected_genes_per_cell": np.median(detected.getnnz(axis=1)),
                }
            )
    pd.DataFrame(shared_detection).to_csv(
        paths["tables"] / "recount_ocelli_shared_detection.csv", index=False
    )
    stats = []
    coverage = []
    for name, a, new, published in zip(
        ("spliced", "unspliced"), raw, matched_new, matched_old, strict=True
    ):
        total_new = np.asarray(new.sum(axis=1)).ravel()
        total_old = np.asarray(published.sum(axis=1)).ravel()
        current_positive = a > 0
        detected_genes = np.asarray(current_positive.getnnz(axis=0)).ravel()
        libraries = np.asarray(a.sum(axis=1)).ravel()
        detected_per_cell = current_positive.getnnz(axis=1)
        for source, scope, values in (
            ("recount", "full_training_cohort", a),
            ("recount", "common_cells_and_accessions", new),
            ("ocelli", "common_cells_and_accessions", published),
        ):
            for metric, distribution in (
                ("molecules_per_cell", np.asarray(values.sum(axis=1)).ravel()),
                ("detected_genes_per_cell", (values > 0).getnnz(axis=1)),
                ("detection_fraction_per_gene", (values > 0).getnnz(axis=0) / values.shape[0]),
            ):
                quantiles = (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)
                coverage.extend(
                    {
                        "layer": name,
                        "source": source,
                        "scope": scope,
                        "metric": metric,
                        "quantile": q,
                        "value": value,
                    }
                    for q, value in zip(
                        quantiles, np.quantile(distribution, quantiles), strict=True
                    )
                )
        positive_union = (new > 0).maximum(published > 0).nnz
        exact_all = 1 - (new != published).nnz / np.prod(new.shape)
        statements = {
            "layer": name,
            "new_total": int(a.sum()),
            "new_detected_genes": int(np.count_nonzero(detected_genes)),
            "new_nonzero_cells": int(np.count_nonzero(libraries)),
            "matched_cells": len(shared),
            "matched_genes": len(genes),
            "same_count_entries": exact_all,
            "same_count_at_either_detected_entry": (
                1 - (new != published).nnz / positive_union if positive_union else None
            ),
            "spearman_matched_totals": spearmanr(total_new, total_old).statistic,
            "new_library_median": float(np.median(libraries)),
            "new_detected_genes_per_cell_median": float(np.median(detected_per_cell)),
            "published_matched_library_median": float(np.median(total_old)),
        }
        stats.append(statements)
    pd.DataFrame(stats).to_csv(paths["tables"] / "recount_ocelli_concordance.csv", index=False)
    pd.DataFrame(coverage).to_csv(paths["tables"] / "recount_coverage_quantiles.csv", index=False)
    per_gene, panel = [], []
    for gene in reader.paired.targets:
        new_key = reader.genes.get_indexer([gene])[0]
        old_key = indexed_old.get_indexer([indexed_new[new_key]])[0] if new_key >= 0 else -1
        data = [x[:, new_key].toarray().ravel() for x in raw] if new_key >= 0 else []
        prev = [x[:, old_key].toarray().ravel() for x in old_counts] if old_key >= 0 else []
        panel.append(
            {
                "gene": gene,
                "recount_annotated": new_key >= 0,
                "ocelli_annotated": old_key >= 0,
                "recount_spliced_detected": int(np.count_nonzero(data[0])) if data else None,
                "recount_unspliced_detected": int(np.count_nonzero(data[1])) if data else None,
                "recount_joint_detected": int(np.sum((data[0] > 0) & (data[1] > 0)))
                if data
                else None,
                "recount_joint_detected_shared": (
                    int(np.sum((data[0][all_rows] > 0) & (data[1][all_rows] > 0))) if data else None
                ),
                "ocelli_joint_detected_shared": int(np.sum((prev[0] > 0) & (prev[1] > 0)))
                if prev
                else None,
                "missing_reason": (
                    "absent_or_ambiguous_annotation"
                    if not data
                    else "no_assigned_molecule_in_either_layer"
                    if not np.any(data)
                    else ""
                ),
            }
        )
        for j, layer in enumerate(("spliced", "unspliced")):
            new_values = data[j][all_rows] if data else None
            old_values = prev[j] if prev else None
            per_gene.append(
                {
                    "gene": gene,
                    "layer": layer,
                    "paired_training_cells": len(shared),
                    "recount_detection": None if new_values is None else np.mean(new_values > 0),
                    "published_detection": None if old_values is None else np.mean(old_values > 0),
                    "spearman": (
                        None
                        if old_values is None
                        or new_values is None
                        or not np.ptp(old_values)
                        or not np.ptp(new_values)
                        else spearmanr(new_values, old_values).statistic
                    ),
                }
            )
    pd.DataFrame(per_gene).to_csv(paths["tables"] / "recount_gene_concordance.csv", index=False)
    pd.DataFrame(panel).to_csv(paths["tables"] / "recount_target_coverage.csv", index=False)
    with h5py.File(reader.path) as handle:
        ambiguous = int(sparse_dataset(handle["layers/ambiguous"])[:].sum())
    frozen_train = reader.paired.selected_ids("train")
    old_train = old.selected_ids("train")
    labels = reader.paired.partitions.loc[shared, "cell_type"].to_numpy()
    published_labels = old.obs.iloc[old.ids.get_indexer(shared)].celltype.to_numpy()
    label_table = pd.crosstab(published_labels, labels)
    label_table.rename_axis(index="ocelli", columns="frozen").to_csv(
        paths["tables"] / "recount_annotation_comparison.csv"
    )
    write_json(
        paths["metrics"] / "recount_summary.json",
        {
            "cells": len(cells),
            "genes": len(indexed_new),
            "frozen_training_lineage_cells": len(frozen_train),
            "recounted_fraction_of_training_lineage": len(cells) / len(frozen_train),
            "ocelli_training_lineage_cells": len(old_train),
            "training_cells_shared_with_ocelli": len(shared),
            "accessions_shared_with_ocelli": len(genes),
            "target_genes_found": [g for g in reader.paired.targets if g in reader.genes],
            "ambiguous_molecules": ambiguous,
            "counted_molecules_all_layers": sum(row["new_total"] for row in stats) + ambiguous,
            "annotation_disagreements": {
                "frozen_labels": "exact agreement with source-author crosswalk",
                "ocelli": "inherits documented Phase 5A discrepancies; no remapping",
                "ocelli_literal_disagreements_in_shared_training": int(
                    np.count_nonzero(labels != published_labels)
                ),
            },
            "layer_counts": stats,
        },
    )


def kinetics(root, paths):
    work = paths["work"]
    marker = work / "recount_complete.json"
    if not marker.exists():
        write_json(
            paths["metrics"] / "kinetic_status.json",
            {
                "status": "blocked_by_missing_full_recount",
                "historical_qualifying_genes": 0,
                "pilot_used_for_kinetics": False,
            },
        )
        print("Kinetics gated by the full training recount", flush=True)
        return
    record = json.loads(marker.read_text())
    source = work / record["path"]
    if file_digest(source) != record["sha256"] or record["partition"] != "train":
        raise ValueError("Recount count manifest is invalid")
    reader = RecountInputs(root, source)
    compare_counts(reader, paths)
    config = yaml.safe_load((root / "configs/phase5a.yaml").read_text())
    *_, tables, gate = velocity_stage(reader, config, paths)
    previous = pd.read_csv(paths["tables"] / "phase5a_historical_kinetic_quality.csv")
    previous.merge(
        tables["primary"],
        on="gene_id",
        suffixes=("_phase5a", "_phase5b"),
        validate="one_to_one",
    ).to_csv(paths["tables"] / "phase5b_vs_phase5a_kinetic_quality.csv", index=False)
    write_json(
        paths["metrics"] / "kinetic_status.json",
        gate
        | {
            "historical_qualifying_genes": 0,
            "pilot_used_for_kinetics": False,
        },
    )
    write_json(work / "kinetic_measurement_ledger.json", reader.log)
    print("Unchanged Phase 5A kinetic gate", gate["status"], gate["qualified_genes"], flush=True)


def velocity_predict(root, paths):
    gate = json.loads((paths["metrics"] / "kinetic_status.json").read_text())
    if gate["status"] != "passed":
        write_json(
            paths["metrics"] / "velocity_prediction.json",
            {
                "status": gate["status"],
                "models_fit": 0,
                "evaluation_measurements_opened": False,
                "qualified_genes": gate.get("qualified_genes", []),
            },
        )
        print("Velocity prediction gate closed", flush=True)
        return
    from cisreg.models.phase11_velocity_learning import fit_and_evaluate

    fit_and_evaluate(root, paths)

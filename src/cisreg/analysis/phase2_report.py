"""Evidence-derived Phase 2 report with explicit scientific stop conditions."""

import json

import pandas as pd

from cisreg.phase1 import _markdown_table, clean_json


def phase2_report(root, paths, result):
    """Report only executed stages and actual measurements."""
    meta = result["trajectory"]
    gate = meta["gate"]
    outcome = result["targets"]
    frame = pd.read_csv(paths["data"] / "cell_partitions.csv", index_col="cell_id")
    active = frame[frame.partition.ne("excluded")]
    split_table = (
        active.groupby(["partition", "cell_type"], observed=True).size().unstack(fill_value=0)
    )
    gate_table = pd.DataFrame(gate["checks"].items(), columns=["Prespecified check", "Passed"])
    measurements = {
        "Primary training cells": meta["primary_training_cells"],
        "Training TAC cells": gate["n_training_TAC"],
        "Training hair-shaft cells": gate["n_training_hair_shaft"],
        "Root-component coverage": gate["root_component_fraction"],
        "Endpoint median separation": gate["population_separation"],
        "Terminal-module binned Spearman": gate["terminal_module_rho"],
        "Median stability Spearman (self comparison excluded)": gate["median_stability_rho"],
        "Minimum stability Spearman": gate["minimum_stability_rho"],
    }
    marker_values = pd.DataFrame(
        meta["chosen_root_marker_expression"].items(), columns=["Gene", "Root log-expression"]
    )
    projection = pd.DataFrame(
        result["validation_projection"].items(), columns=["Diagnostic", "Value"]
    )
    sections = [
        "# Phase 2: Training-Only Trajectories and Per-Gene Targets",
        "## Execution status",
        f"Stage 2A: **{meta['status']}**. Stage 2B: **{outcome['status']}**.",
        "Raw data and all snapshotted Phase 1 artifacts passed checksum preservation checks. "
        "No prediction models, regulatory associations, or ATAC-based selection were fitted.",
        "## Biological rationale and frozen partitions",
        "TAC-1 and TAC-2 are independently evaluated root-like states, not an "
        "assumed ordered pair. "
        "Hair shaft is the primary terminal hypothesis; IRS and medulla are "
        "alternative annotated endpoints. "
        "This late-anagen snapshot does not observe chronological differentiation. "
        "The [original SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) "
        "motivates the candidate biology.",
        _markdown_table(split_table.reset_index()),
        "Cells outside the five candidate populations: "
        f"**{frame.partition.eq('excluded').sum():,}**.",
        "New 70/15/15 metadata-stratified partitions use seed 42 and sorted cell "
        "IDs; inherited labels "
        "are preserved separately. No verified biological replicate field exists."
        " Barcode plates are not "
        "treated as replicates. Within-sample similarity limits generalization claims.",
        "## Training-only trajectory and branch support",
        "Full-library normalization to 10,000 and one log1p transform precede fresh training HVGs "
        "and centered 30-component PCA. Exact Gaussian kNN graphs use k=15/30/50. "
        "Terminal-anchor absorption is an RNA graph-support diagnostic, not observed fate. "
        "TACs require hair-shaft-leading support at all settings and probability >=0.60 at k=30. "
        "Annotated hair-shaft cells are retained. IRS, medulla and ambiguous TACs"
        " are excluded from "
        "primary references. This favors RNA-resolvable cells and may omit primed cells where ATAC "
        "would be most informative.",
        _markdown_table(
            pd.DataFrame(
                meta["primary_population_counts"].items(),
                columns=["Primary training population", "Cells"],
            )
        ),
        f"Candidate training cells: **{meta['candidate_training_cells']:,}**; "
        f"excluded from primary training branch: **{meta['excluded_training_cells']:,}**.",
        "## Root selection and trajectory validation",
        f"Chosen root: `{meta['root']['cell_id']}` ({meta['root']['population']}).",
        "Roots are the PCA medoid and two seeded alternatives within the upper quartile of "
        "standardized Dlx3/Shh-minus-terminal expression in each TAC population. Population median "
        "early-state scores choose the primary population; ties use population name then cell ID. "
        "No model performance enters root selection. Marker/trajectory "
        "consistency from the same RNA "
        "data is not independent experimental validation.",
        _markdown_table(marker_values),
        "Zero measurements do not demonstrate early-marker positivity. Candidate-root expressions "
        "and marker detection rates are saved in phase2_root_candidates.csv and "
        "phase2_marker_evidence.csv.",
        "Diffusion maps and DPT use ten components and no DPT branching. Finite training values "
        "define the [0,1] scale; disconnected cells remain unassigned. "
        "Operational thresholds were prespecified and were not relaxed after inspection.",
        _markdown_table(gate_table),
        _markdown_table(
            pd.DataFrame(measurements.items(), columns=["Measurement", "Observed value"])
        ),
        "![Training pseudotime](../../results/figures/trajectory/mouse_skin_pseudotime.png)\n"
        "![Branch connectivity](../../results/figures/trajectory"
        "/mouse_skin_branch_connectivity.png)\n"
        "![Root diagnostics](../../results/figures/trajectory/mouse_skin_root_diagnostics.png)\n"
        "![Marker trends](../../results/figures/trajectory/mouse_skin_marker_trends.png)\n"
        "![Root and graph "
        "stability](../../results/figures/trajectory/mouse_skin_pseudotime_stability.png)",
        "## Held-out projection diagnostics",
        "Validation cells use frozen training PCA and a 15-neighbor "
        "inverse-distance training index. "
        "Projected pseudotime is approximate, unlike exact training DPT. "
        "Reliability requires neighbor "
        "pseudotime SD <=0.15 and mean distance below the training leave-one-out 99th percentile. "
        "Validation diagnostics do not alter root, graph, branch, or threshold choices.",
        _markdown_table(projection),
    ]
    if not gate["passed"]:
        failed = [name for name, passed in gate["checks"].items() if not passed]
        sections.extend(
            [
                "## Scientific blocker and specific alternative",
                "Failed checks: " + ", ".join(failed) + ".",
                "Stage 2B was not executed. No prediction genes were selected, no reference curves "
                "were fitted, no targets or horizon-sensitivity results "
                "were generated, and no test "
                "expression was accessed. The target-gene-exclusion sensitivity cannot run without "
                "a defensible primary trajectory and selected targets.",
                "The next specific alternative is a separate, prespecified TAC-1-rooted versus "
                "TAC-2-rooted training-only analysis, accompanied by a "
                "broader independently supported "
                "early-state marker panel. First resolve root identity "
                "and endpoint ordering; do not "
                "lower thresholds merely to obtain targets. For missing connectivity, investigate "
                "intermediate populations rather than forcing graph connections.",
            ]
        )
    else:
        sections.extend(
            [
                "## Target selection and construction",
                json.dumps(clean_json(outcome), indent=2),
                "Training-only expression coverage, 20-bin trends, "
                "literature relevance and reference "
                "support select 5–8 genes. Symbols remain dataset feature IDs; no Ensembl"
                " mappings are invented. "
                "Five reference folds exclude each query fold. Frozen full-training "
                "references label held-out cells.",
                "Epanechnikov bandwidth is 0.05, with >=30 reference "
                "cells, effective size >=20, and "
                ">=5 references on each side. Zeros remain observations."
                " Unsupported rows retain null "
                "labels and reasons. Horizons are 0.05/0.10/0.15, with 0.10 primary. "
                "Test targets are generated after training-choice freezing; test outcome "
                "distributions are sealed.",
            ]
        )
    sections.extend(
        [
            "## Circularity and interpretation",
            "For a frozen curve, future_expression = mu_g(t + delta)"
            " is deterministic from pseudotime, "
            "branch and reference-fold identity. delta_expression additionally "
            "subtracts current expression. "
            "Flexible pseudotime-plus-current-expression inputs can reconstruct these"
            " labels by construction. "
            "This cannot establish independent ATAC information conditional on those "
            "inputs or biological "
            "foresight. Cross-fitting curve references does not cross-fit trajectory "
            "fitting or gene selection. "
            "Excluding target genes does not remove correlated RNA information or the"
            " reference-curve identity. "
            "Quantitative circularity diagnostics are produced only "
            "when Stage 2B actually executes.",
            "## Reproduction and next steps",
            "```bash\nsource .venv/bin/activate\npython -m cisreg.phase2 --stage all\n"
            "python scripts/validate_phase2_outputs.py\npython -m ruff check .\n"
            "python -m ruff format --check .\npython -m pytest\npython -m pip check\n```",
            "Use --stage trajectory for Stage 2A. --stage targets requires an "
            "existing passing Stage 2A "
            "with matching provenance. Tests and artifact checks are recorded in "
            "phase2_validation.json. "
            "A scientific Stage 2A blocker is a valid diagnostic "
            "outcome, and does not make this run "
            "ready for regression experiments. Human analysis, raw files and Phase 1 "
            "outputs are preserved.",
        ]
    )
    paths["report"].write_text("\n\n".join(sections) + "\n")

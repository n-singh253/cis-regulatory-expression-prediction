"""Audit original selection and compare fixed, training-only TAC-rooted hypotheses."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import yaml

from cisreg.analysis.lineage import (
    TACS,
    TERMINALS,
    branch_support,
    primary_branch_mask,
    training_graph,
)
from cisreg.analysis.recovery import (
    component_summary,
    evaluate_candidate,
    population_marker_evidence,
)
from cisreg.analysis.recovery_plots import (
    audit_plot,
    candidate_plot,
    comparison_plot,
    marker_plot,
    paga_plot,
)
from cisreg.analysis.trajectory import candidate_roots, marker_matrix, standardized_marker_scores
from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import align_paired, log_normalize
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.phase1 import _markdown_table, artifacts, artifacts_valid, persist_frame, write_json
from cisreg.phase2 import PartitionReader, versions

LOG = logging.getLogger("cisreg.recovery")


def locations(root):
    paths = {
        "data": root / "data/interim/mouse_skin/phase2a_recovery",
        "results": root / "results/phase2a_recovery",
        "report": root / "reports/interim/phase2a_recovery.md",
    }
    paths.update({k: paths["results"] / k for k in ["tables", "metrics", "figures"]})
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def protected_snapshot(root):
    """The original failed experiment and all earlier data are immutable in recovery."""
    original = root / "data/interim/mouse_skin/phase2"
    phase1 = json.loads((original / "phase1_preservation.json").read_text())
    if not artifacts_valid(root, phase1):
        raise ValueError("Phase 1 preservation validation failed")
    files = [p for p in original.rglob("*") if p.is_file()]
    files += list((root / "results/figures/trajectory").glob("*.png"))
    files += list((root / "results/tables").glob("phase2_*.csv"))
    files += list((root / "results/metrics").glob("phase2_*.json"))
    files += [
        root / "results/tables/trajectory_diagnostics.csv",
        root / "reports/interim/phase2_summary.md",
        root / "configs/mouse_skin.yaml",
    ]
    return phase1 | artifacts(root, files)


def restore_scores(counts, state_path):
    """Reconstruct only saved train-fitted scores to replay original filtering faithfully."""
    state = np.load(state_path)
    log = log_normalize(counts, state="count_like")
    scores = np.asarray(log[:, state["keep"]][:, state["hvg_mask"]] @ state["pca_components"].T)
    scores -= state["pca_mean"] @ state["pca_components"].T
    return scores


def audit_original(root, source_obs, partitions, counts, train_ids, paths):
    """Reconcile every original selected ID and stage without reading held-out expression."""
    original = root / "data/interim/mouse_skin/phase2"
    branch = pd.read_csv(original / "training_branch_support.csv", index_col="cell_id")
    assignments = pd.read_csv(original / "trajectory_assignments.csv", index_col="cell_id")
    primary = pd.read_csv(original / "training_trajectory_assignments.csv", index_col="cell_id")
    assert branch.index.equals(train_ids)
    assert np.array_equal(
        branch.cell_type.to_numpy(), partitions.loc[train_ids, "cell_type"].to_numpy()
    )
    saved_joint = original / "joint_training_preprocessing.npz"
    state = np.load(saved_joint)
    assert np.array_equal(state["training_ids"], train_ids.to_numpy(dtype=str))
    scores = restore_scores(counts, saved_joint)
    probabilities, joint_components, paga = {}, [], {}
    for k in [15, 30, 50]:
        graph = training_graph(scores, n_neighbors=k, seed=42)
        values, components = branch_support(graph.obsp["connectivities"], branch.cell_type)
        expected = branch[[f"k{k}_{t}" for t in TERMINALS]].to_numpy()
        if not np.allclose(values, expected, atol=1e-5, equal_nan=True):
            raise ValueError(f"Original absorption probabilities cannot be replayed at k={k}")
        probabilities[k] = values
        groups, _ = component_summary(graph.obsp["connectivities"], branch.cell_type)
        groups["neighbors"] = k
        joint_components.append(groups)
        graph.obs["population"] = pd.Categorical(branch.cell_type.to_numpy())
        sc.tl.paga(graph, groups="population")
        labels = graph.obs.population.cat.categories
        paga[k] = pd.DataFrame(
            graph.uns["paga"]["connectivities"].toarray(), index=labels, columns=labels
        )
        persist_frame(paga[k], paths["tables"] / f"joint_training_paga_k{k}.csv")
    replay_mask = primary_branch_mask(branch.cell_type, probabilities)
    if not np.array_equal(replay_mask, branch.eligible_primary_branch.to_numpy()):
        raise ValueError("Original branch mask differs from replayed implementation")
    assert np.array_equal(branch.index[replay_mask], primary.index)
    primary_state = np.load(original / "training_trajectory.npz")
    assert np.array_equal(primary_state["ids"], primary.index.to_numpy(dtype=str))
    component_rows = []
    for k in [15, 30, 50]:
        graph = training_graph(primary_state["scores"], n_neighbors=k, seed=42)
        root = int(json.loads((original / "trajectory_metadata.json").read_text())["root"]["row"])
        table, labels = component_summary(
            graph.obsp["connectivities"], primary.cell_type, root=root
        )
        table["neighbors"] = k
        component_rows.append(table)
        if k == 30:
            assert np.array_equal(labels == labels[root], np.isfinite(primary_state["pseudotime"]))
    audit_rows, reasons = [], []
    for population in [*TACS, *TERMINALS]:
        available = int(source_obs.cell_type.eq(population).sum())
        candidate = int(partitions.cell_type.eq(population).sum())
        for partition in ["train", "validation", "test"]:
            subset = partitions[
                (partitions.cell_type == population) & (partitions.partition == partition)
            ]
            n_split = len(subset)
            if partition == "train":
                n_branch = int(primary.cell_type.eq(population).sum())
                n_component = int((primary.cell_type.eq(population) & primary.eligible).sum())
                stages = [
                    ("available", available, False),
                    ("candidate_lineage", candidate, True),
                    ("training_split", n_split, True),
                    ("joint_graph_available", n_split, False),
                    ("branch_filter", n_branch, True),
                    ("root_component", n_component, True),
                    ("projection_eligibility", n_component, False),
                    ("final_trajectory", n_component, True),
                ]
            elif partition == "validation":
                a = assignments.loc[subset.index]
                branch_n = int(a.branch.eq("hair_shaft_conditioned").sum())
                eligible_n = int(a.eligible.sum())
                stages = [
                    ("available", available, False),
                    ("candidate_lineage", candidate, True),
                    ("validation_split", n_split, True),
                    ("joint_graph_available", n_split, False),
                    ("branch_filter", branch_n, True),
                    ("root_component", branch_n, False),
                    ("projection_eligibility", eligible_n, True),
                    ("final_trajectory", eligible_n, True),
                ]
            else:
                stages = [
                    ("available", available, False),
                    ("candidate_lineage", candidate, True),
                    ("test_split", n_split, True),
                    ("joint_graph_available", None, False),
                    ("branch_filter", None, False),
                    ("root_component", None, False),
                    ("projection_eligibility", None, False),
                    ("final_trajectory", None, False),
                ]
                assert assignments.loc[subset.index, "pseudotime"].isna().all()
            for name, n, applied in stages:
                audit_rows.append(
                    {
                        "population": population,
                        "partition": partition,
                        "stage": name,
                        "n_cells": n,
                        "operation_applied": applied,
                        "note": "test expression unopened; not evaluated" if n is None else "",
                    }
                )
    labels = branch.cell_type.to_numpy()
    finite = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in probabilities.values()])
    leading = np.logical_and.reduce(
        [np.argmax(np.nan_to_num(p, nan=-1), axis=1) == 0 for p in probabilities.values()]
    )
    reason = np.where(
        np.isin(labels, TERMINALS[1:]),
        "annotated_alternative_endpoint",
        np.where(
            ~finite,
            "no_terminal_anchor_support",
            np.where(
                ~leading,
                "hair_not_leading_at_all_k",
                np.where(probabilities[30][:, 0] < 0.6, "hair_probability_below_0.60", "retained"),
            ),
        ),
    )
    for row, cell_id in enumerate(train_ids):
        reasons.append(
            {
                "cell_id": cell_id,
                "cell_type": labels[row],
                "reason": reason[row],
                "retained": bool(replay_mask[row]),
                "hair_probability_k30": probabilities[30][row, 0],
            }
        )
    reason_table = pd.DataFrame(reasons)
    assert np.array_equal(reason_table.reason.eq("retained"), replay_mask)
    # Explain sparse-score ties and selection bias without changing the old root rule.
    all_markers = marker_matrix(log_normalize(counts, state="count_like"), state["feature_ids"])
    bias_rows = []
    for population in TACS:
        for retained in [False, True]:
            subset = (labels == population) & (replay_mask == retained)
            for gene in all_markers:
                values = all_markers[gene].to_numpy()[subset]
                bias_rows.append(
                    {
                        "population": population,
                        "retained": retained,
                        "gene": gene,
                        "n_cells": int(subset.sum()),
                        "detection_rate": float((values > 0).mean()),
                        "mean_log_expression": float(values.mean()),
                    }
                )
    persist_frame(
        pd.DataFrame(bias_rows), paths["tables"] / "original_filter_marker_bias.csv", index=False
    )
    old_markers = all_markers.loc[replay_mask].reset_index(drop=True)
    old_scores = standardized_marker_scores(old_markers)
    old_roots, old_chosen = candidate_roots(
        primary_state["scores"], primary.cell_type, primary.index, old_scores
    )
    old_meta = json.loads((original / "trajectory_metadata.json").read_text())
    assert old_chosen["cell_id"] == old_meta["root"]["cell_id"]
    assert [r["cell_id"] for r in old_roots] == [r["cell_id"] for r in old_meta["roots_considered"]]
    root_pools = []
    early_score = (old_scores.early_score - old_scores.terminal_score).to_numpy()
    for population in TACS:
        selected = primary.cell_type.eq(population).to_numpy()
        threshold = float(np.quantile(early_score[selected], 0.75))
        root_pools.append(
            {
                "population": population,
                "n_cells": int(selected.sum()),
                "median_early_minus_terminal": float(np.median(early_score[selected])),
                "upper_quartile_threshold": threshold,
                "cells_meeting_tied_quantile": int((early_score[selected] >= threshold).sum()),
            }
        )
    persist_frame(
        pd.DataFrame(root_pools), paths["tables"] / "original_root_score_audit.csv", index=False
    )
    audit = pd.DataFrame(audit_rows)
    persist_frame(audit, paths["tables"] / "cell_selection_audit.csv", index=False)
    persist_frame(
        reason_table, paths["data"] / "original_cell_selection_reasons.csv.gz", index=False
    )
    persist_frame(
        reason_table.groupby(["cell_type", "reason"]).size().rename("n_cells").reset_index(),
        paths["tables"] / "selection_reason_counts.csv",
        index=False,
    )
    persist_frame(
        pd.concat(joint_components), paths["tables"] / "original_joint_components.csv", index=False
    )
    persist_frame(
        pd.concat(component_rows), paths["tables"] / "original_primary_components.csv", index=False
    )
    audit_plot(audit, paths["figures"] / "cell_selection_audit.png")
    paga_plot(paga, paths["figures"] / "joint_training_paga.png")
    return {
        "branch_mask_exactly_reproduced": True,
        "absorption_probabilities_reproduced": True,
        "all_primary_ids_reconciled": True,
        "cell_label_mismatches": 0,
        "test_expression_unaccessed": True,
        "original_root_ids_reproduced": True,
        "original_population_scores_tied": bool(
            np.isclose(
                root_pools[0]["median_early_minus_terminal"],
                root_pools[1]["median_early_minus_terminal"],
            )
        ),
        "primary_component_cells": int(primary.eligible.sum()),
        "original_primary_cells": len(primary),
        "training_branch_counts": reason_table.groupby(["cell_type", "retained"]).size().to_dict(),
    }, audit


def run_candidate(case, counts, ids, obs, genes, config, paths):
    names = case["populations"]
    mask = obs.cell_type.isin(names).to_numpy()
    selected_ids, selected_obs = ids[mask], obs.loc[ids[mask]].copy()
    selected_obs["cell_type"] = selected_obs.cell_type.astype(str)
    x = counts[mask]
    features = TrainingRNAFeatures(**config["rna"], seed=config["seed"]).fit(x, genes, selected_ids)
    scores = features.transform(x, genes)
    expression = log_normalize(x, state="count_like")
    panels = {
        "terminal": config["panels"][case["endpoint_panel"]],
        "cycling": config["panels"]["cycling"],
        "progenitor": config["panels"]["progenitor"],
        "context": config["panels"]["context"],
    }
    evidence, markers = population_marker_evidence(
        expression, genes, selected_obs.cell_type.to_numpy(), panels
    )
    summary, comparisons, components, time, coords = evaluate_candidate(
        scores,
        selected_obs.cell_type.to_numpy(),
        selected_ids,
        case["root_population"],
        case["endpoint"],
        markers,
        panels,
        config,
    )
    summary.update(
        experiment=case["name"],
        role=case["role"],
        root_population=case["root_population"],
        endpoint=case["endpoint"],
    )
    directory = paths["data"] / case["name"]
    directory.mkdir(parents=True, exist_ok=True)
    features.save(directory / "training_features.npz")
    np.savez_compressed(
        directory / "trajectory.npz",
        ids=selected_ids.to_numpy(dtype=str),
        scores=scores,
        pseudotime=time,
        diffusion=coords,
    )
    assignments = selected_obs[["cell_type", "partition"]].copy()
    assignments["pseudotime"] = time
    assignments["assigned"] = np.isfinite(time)
    persist_frame(assignments, directory / "assignments.csv")
    write_json(directory / "result.json", summary)
    persist_frame(comparisons, paths["tables"] / f"{case['name']}_stability.csv", index=False)
    persist_frame(components, paths["tables"] / f"{case['name']}_components.csv", index=False)
    persist_frame(evidence, paths["tables"] / f"{case['name']}_markers.csv", index=False)
    candidate_plot(
        case["name"],
        selected_obs,
        summary["root"],
        case["endpoint"],
        scores,
        coords,
        time,
        comparisons,
        markers,
        panels["terminal"],
        paths["figures"] / f"{case['name']}.png",
    )
    return summary


def report(paths, result, audit, evidence):
    summary = pd.DataFrame(result["experiments"])
    selected = summary[
        [
            "experiment",
            "role",
            "n_cells",
            "root_cells",
            "endpoint_cells",
            "root_component_fraction",
            "endpoint_separation",
            "median_stability",
            "minimum_stability",
            "module_rho",
            "passed",
        ]
    ]
    original = audit[audit.partition.eq("train")].pivot(
        index="population", columns="stage", values="n_cells"
    )
    original = original[
        [
            "available",
            "candidate_lineage",
            "training_split",
            "branch_filter",
            "root_component",
            "final_trajectory",
        ]
    ]
    details = []
    for case in result["experiments"]:
        failed = [name for name, passed in case["checks"].items() if not passed]
        details.append(
            {
                "experiment": case["experiment"],
                "root_id": case["root"]["cell_id"],
                "failed_checks": ", ".join(failed) if failed else "none",
            }
        )
    population_evidence = evidence[
        evidence.gene.isin(
            ["Dlx3", "Shh", "Lef1", "Gata3", "Foxq1", "Mki67", "Wnt3", "Krt31", "Tchh"]
        )
    ]
    sections = [
        "# Phase 2A Recovery: Selection Audit and Hair-Follicle Trajectories",
        f"## Completion decision: {result['decision']}",
        "This recovery is an independent experiment. The "
        "original failed experiment, frozen partitions, raw data"
        " and Phase 1 outputs were preserved. Only training "
        "expression was read. No targets, gene selection for "
        "prediction, or prediction models were generated.",
        "## Why the original counts were reduced",
        _markdown_table(original.reset_index()),
        "The apparent discrepancy combines different "
        "denominators: Phase 1 counts include all partitions; "
        "the reported Phase 2 counts are branch-filtered "
        "training cells. New frozen 70/15/15 partitions left "
        "2,289 TAC-1, 677 TAC-2 and 794 hair-shaft training "
        "cells. The explicit RNA absorption filter then removed "
        "2,060 TAC-1 and 595 TAC-2 cells. It required hair shaft"
        " to lead at all k=15/30/50 and probability >=0.60 at "
        "k=30. All 794 hair-shaft training cells were retained. "
        "Root-component selection removed none of these 1,105 "
        "cells.",
        "The original training PCA, Gaussian graphs, absorption "
        "probabilities, branch mask and cell IDs were replayed "
        "and reconciled. No accidental label mismatch, hidden "
        "gene/cell QC cutoff, positional alignment error or "
        "unexplained loss was found. The deliberate restriction "
        "removed about 90% of TAC-1 and 88% of TAC-2 training "
        "cells. This can remove uncommitted/weakly "
        "RNA-resolvable progenitors and select "
        "late/lineage-biased cells, potentially excluding "
        "exactly the cells relevant to chromatin priming. "
        "Exclusion does not establish that a cell is "
        "biologically irrelevant.",
        "The old root rule was also replayed: population "
        "early-score medians tied under sparse Dlx3/Shh "
        "measurements, invoking the prespecified population-name"
        " tie break. The tied upper-quartile rule admitted more "
        "than one quarter of cells when many scores were "
        "identical. These are limitations of a sparse "
        "root-scoring heuristic, not evidence that a "
        "zero-expression cell or its entire population is "
        "biologically invalid. original_root_score_audit.csv and"
        " original_filter_marker_bias.csv quantify these "
        "effects.",
        "The long audit CSV distinguishes training graph fitting"
        " from validation projection. Test "
        "graph/branch/projection stages are marked not "
        "evaluated, not zero retained. Original validation "
        "eligibility was reconstructed from saved outputs only; "
        "no validation expression was used in recovery "
        "decisions.",
        "![Original selection audit](../../results/phase2a_recov"
        "ery/figures/cell_selection_audit.png)",
        "## Literature and biological hypotheses",
        "The [original SHARE-seq study](https://pmc.ncbi.nlm.nih"
        ".gov/articles/PMC7669735/) supports distinct TAC roots "
        "and IRS, medulla and cuticle/cortex trajectories; it "
        "does not establish a TAC-1 to TAC-2 sequence. We "
        "prespecified both TAC populations against all three "
        "endpoints, plus combined-TAC hair-shaft controls, "
        "before fitting recovery trajectories.",
        "[Yang et "
        "al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5510744/)"
        " supports heterogeneous TAC programs and Shh-associated"
        " nascent TACs. [Genander et "
        "al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4276600/)"
        " supports Gata3-associated IRS differentiation. [Potter"
        " et al.](https://pubmed.ncbi.nlm.nih.gov/16835220/) "
        "supports Foxq1-associated medulla differentiation. "
        "Shared structural markers, including Tchh, are not "
        "treated as exclusive fate labels. Cycling markers "
        "corroborate a proliferative population but do not prove"
        " temporal position.",
        "## Population-level marker evidence",
        _markdown_table(population_evidence),
        "All values above are from training cells after "
        "full-library normalization/log1p. Availability and "
        "missingness are separately recorded; unmeasured Krt85 "
        "is not imputed as zero. Roots are population PCA "
        "medoids with two seeded central alternatives, not cells"
        " selected by individual sparse marker positivity. A "
        "zero in any one root cell is never an exclusion rule. "
        "Population marker evidence and annotation priors are "
        "consistency evidence, not independent lineage tracing.",
        "![Population markers](../../results/phase2a_recovery/figures/population_markers.png)",
        "## Connectivity and exact experiment definitions",
        "Every pairwise candidate includes all annotated "
        "training cells in its root and endpoint populations, "
        "without the previous branch-probability prefilter or "
        "new biological QC. Combined-TAC hair-shaft controls "
        "include both TAC populations and evaluate one specified"
        " TAC root population at a time. Each candidate gets "
        "fresh training-only 2,000-HVG/30-PC fitting, Gaussian "
        "exact kNN graphs at k=15/30/50, ten-component diffusion"
        " maps and ten-component DPT. k=30 and the population "
        "medoid are always primary. No graph, root or embedding "
        "was chosen for visual attractiveness or based on "
        "prediction performance.",
        "Every graph component is tabulated. DPT is fit only in "
        "each proposed root's actual connected component; other "
        "cells remain unassigned. Full five-population training "
        "PAGA is a connectivity diagnostic, not a chronology or "
        "a fate guarantee.",
        "![Training PAGA](../../results/phase2a_recovery/figures/joint_training_paga.png)",
        "## Metric definitions and unchanged thresholds",
        "Recovery stability is assessed within each named "
        "TAC-root population (three roots, three k values). The "
        "old pooled-root experiment compared roots from both TAC"
        " annotations. This is an explicitly different "
        "biological lineage hypothesis, not a claim that the "
        "mixed-root system now passes. The combined-TAC controls"
        " disclose the continuing difficulty with pooling these "
        "states. The root-cell rule also changes from sparse "
        "marker quartiles to representative population geometry;"
        " these changes are not an isolated causal ablation of "
        "one source of failure.",
        "Endpoint separation is median normalized DPT in finite "
        "endpoint cells minus median normalized DPT in finite "
        "cells of the specified root population, using primary "
        "k=30/medoid. It must be >=0.15. Each DPT is scaled to "
        "[0,1] using that training root component's finite "
        "minimum and maximum; these units are not chronological "
        "time and cannot be interpreted as equal elapsed "
        "duration across lineages.",
        "Stability is Spearman rank correlation between the "
        "primary DPT and each of the other eight root/k "
        "assignments on identically identified, jointly finite "
        "training cells. The primary self-comparison is "
        "excluded. All comparisons must be computable and "
        "directions must agree. The median must be >=0.80 and "
        "the minimum >=0.60. Primary root-component coverage "
        ">=90%, >=100 finite root and endpoint cells, "
        "terminal-module binned correlation >=0.50, and two "
        "individual endpoint-marker correlations >=0.30 retain "
        "the original additional safeguards.",
        "The original hair-shaft panel is retained for hair "
        "shaft. IRS and medulla use their separately declared, "
        "biologically appropriate panels with the same numerical"
        " trend criteria; the original failed experiment is "
        "never re-scored with these panels. Recovery also "
        "requires at least two cycling markers enriched at "
        "population level in the root population and at least "
        "two terminal markers enriched in the endpoint "
        "population. These are additional declared corroboration"
        " checks, not independent proof or relaxed quality "
        "gates.",
        _markdown_table(selected),
        _markdown_table(pd.DataFrame(details)),
        "![Comparison](../../results/phase2a_recovery/figures/candidate_comparison.png)",
    ]
    for case in result["experiments"]:
        sections.extend(
            [
                f"### {case['experiment']}",
                f"![{case['experiment']}](../../results/phase2a_recovery/figures/{case['experiment']}.png)",
            ]
        )
    if result["decision"] == "PASS":
        sections += [
            "## Biological conclusion and next action",
            "PASS applies to the recovered annotation-conditioned candidate. The original "
            "experiment remains failed. Keeping all TAC-1 cells does not establish that every "
            "TAC-1 cell is committed to hair shaft. Cycling programs were not regressed out "
            "and could contribute to RNA geometry. This is not chronological timing, lineage "
            "tracing, or regulatory causality.",
            "The prespecified primary-candidate ordering identifies "
            f"{result['recommended_experiment']} as a passing candidate. "
            "All experiments and failures remain reported. This supports a separately "
            "reviewed Stage 2B experiment conditional on this lineage, not observed "
            "descendants. A future Stage 2B must explicitly consume the recovery protocol, "
            "training transform, root and membership; the old blocked run is not unlocked. "
            "No target stage was executed in recovery.",
        ]
    else:
        sections += [
            "## Biological conclusion and next action",
            "BLOCKED: no primary trajectory passed all unchanged "
            "numerical and declared biological checks. RNA-only "
            "snapshot ordering remains insufficiently robust under "
            "these hypotheses. The most defensible next analysis is "
            "a separately prespecified joint RNA+ATAC "
            "lineage/trajectory investigation, motivated by the "
            "original SHARE-seq chromatin-priming evidence, with "
            "training-only fitting, held-out projection and explicit"
            " RNA/pseudotime circularity controls. Such a joint "
            "trajectory must not then be presented as independent "
            "evidence that ATAC predicts an ATAC-defined target. For"
            " a cleaner predictive question, prioritize observed "
            "perturbation/time-course/descendant outcomes or a "
            "clearly labeled cross-sectional task when available; do"
            " not manufacture pseudotime targets merely to proceed.",
        ]
    sections += [
        "## Preservation, validation and reproduction",
        "All original experiment and raw/Phase 1 checksums are "
        "verified before and after recovery. Test membership is "
        "unchanged; the access log contains training rows only. "
        "Results and per-cell assignments are isolated under "
        "phase2a_recovery. Numerical validation and "
        "unit/lint/dependency checks are recorded separately in "
        "the recovery validation JSON.",
        "```bash\nsource .venv/bin/activate\npython -m pip install"
        " -e '.[dev,trajectory]'\npython -m "
        "cisreg.phase2a_recovery\npython "
        "scripts/validate_phase2a_recovery.py --checks\n```",
        "Use --force for a fresh recovery computation; the "
        "original failed experiment is never rerun or "
        "overwritten.",
    ]
    paths["report"].write_text("\n\n".join(sections) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.resolve()
    paths = locations(root)
    config = yaml.safe_load((root / "configs/phase2a_recovery.yaml").read_text())
    original_gate = json.loads((root / "data/interim/mouse_skin/phase2/protocol.json").read_text())[
        "config"
    ]["gate"]
    if config["gate"] != original_gate:
        raise ValueError("Recovery must preserve all original gate thresholds")
    protected = protected_snapshot(root)
    snapshot_path = paths["data"] / "preservation.json"
    if snapshot_path.exists():
        if json.loads(snapshot_path.read_text()) != protected:
            raise ValueError("Original experiment has changed since recovery began")
    else:
        write_json(snapshot_path, protected)
    runtime = versions() | {"igraph": importlib.metadata.version("igraph")}
    source_code = {str(p.relative_to(root)): sha256(p) for p in (root / "src/cisreg").rglob("*.py")}
    fingerprint = hashlib.sha256(
        json.dumps(
            {"config": config, "protected": protected, "versions": runtime, "code": source_code},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    manifest_path = paths["data"] / "completion.json"
    if not args.force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["fingerprint"] == fingerprint and artifacts_valid(root, manifest["artifacts"]):
            LOG.info("Reusing verified recovery outputs; decision %s", manifest["decision"])
            return
    # This file freezes the entire experiment matrix and thresholds before reading expression.
    write_json(
        paths["data"] / "protocol.json",
        {"config": config, "versions": runtime, "fingerprint": fingerprint},
    )
    original = root / "data/interim/mouse_skin/phase2"
    partitions = pd.read_csv(original / "cell_partitions.csv", index_col="cell_id")
    phase1 = json.loads((root / "data/interim/mouse_skin/phase1_result.json").read_text())
    source = root / phase1["embeddings"]["rna"]["processed_path"]
    source_obs, genes = read_metadata(source)
    source_obs.index = pd.Index(source_obs.index.to_numpy(dtype=str), name="cell_id")
    atac_obs, _ = read_metadata(root / phase1["embeddings"]["atac"]["processed_path"])
    atac_obs.index = pd.Index(atac_obs.index.to_numpy(dtype=str), name="cell_id")
    assert np.array_equal(align_paired(source_obs, atac_obs), np.arange(len(source_obs)))
    assert source_obs.cell_type.astype(str).reindex(partitions.index).equals(partitions.cell_type)
    reader = PartitionReader(source, source_obs.index, partitions)
    train_ids = partitions.index[partitions.partition.eq("train")]
    counts = reader.read(train_ids, "fit")
    train_obs = partitions.loc[train_ids].copy()
    LOG.info("Replaying original selection audit on %s training cells", len(train_ids))
    audit_result, audit = audit_original(root, source_obs, partitions, counts, train_ids, paths)
    all_panels = config["panels"]
    evidence, _ = population_marker_evidence(
        log_normalize(counts, state="count_like"),
        genes.index,
        train_obs.cell_type.to_numpy(),
        all_panels,
    )
    persist_frame(evidence, paths["tables"] / "population_marker_evidence.csv", index=False)
    marker_plot(evidence, paths["figures"] / "population_markers.png")
    experiments = []
    for case in config["experiments"]:
        LOG.info("Evaluating fixed candidate %s", case["name"])
        experiments.append(
            run_candidate(case, counts, train_ids, train_obs, genes.index, config, paths)
        )
    # Controls are diagnostic only. Use the prespecified hypothesis ordering,
    # never the graph or root with the best observed metric.
    passed = [r for r in experiments if r["passed"] and r["role"] == "primary_candidate"]
    decision = "PASS" if passed else "BLOCKED"
    result = {
        "decision": decision,
        "recommended_experiment": passed[0]["experiment"] if passed else None,
        "experiments": experiments,
        "audit": audit_result,
        "fingerprint": fingerprint,
        "versions": runtime,
        "access_log": reader.access_log,
        "targets_generated": False,
        "test_partition_sha256": sha256(original / "cell_partitions.csv"),
    }
    if not artifacts_valid(root, protected):
        raise RuntimeError("Protected original artifacts changed during recovery")
    result["raw_phase1_original_phase2_unchanged"] = True
    columns = [
        "experiment",
        "role",
        "root_population",
        "endpoint",
        "n_cells",
        "root_cells",
        "endpoint_cells",
        "root_component_fraction",
        "endpoint_separation",
        "median_stability",
        "minimum_stability",
        "module_rho",
        "passed",
    ]
    summary = pd.DataFrame(experiments)[columns]
    persist_frame(summary, paths["tables"] / "candidate_summary.csv", index=False)
    comparison_plot(summary, paths["figures"] / "candidate_comparison.png")
    write_json(paths["metrics"] / "recovery_results.json", result)
    report(paths, result, audit, evidence)
    files = [p for p in paths["data"].rglob("*") if p.is_file() and p != manifest_path]
    files += [
        p
        for p in paths["results"].rglob("*")
        if p.is_file() and p.name not in {"validation.json", "reproducibility.json"}
    ]
    files.append(paths["report"])
    write_json(
        manifest_path,
        {"fingerprint": fingerprint, "decision": decision, "artifacts": artifacts(root, files)},
    )
    LOG.info("Recovery decision: %s; no targets or prediction models generated", decision)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4):
        main()

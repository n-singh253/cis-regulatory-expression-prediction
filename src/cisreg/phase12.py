"""Workstream 7. Compare matched RNA and joint RNA–ATAC diffusion trajectories."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase12_trajectory import Embeddings, WeightedNeighborhood, nearest
from cisreg.data.phase4_inputs import POPULATIONS, PairedMeasurements
from cisreg.data.phase9_targets import DownstreamGuard, read_json
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import measured_outcomes
from cisreg.phase1 import artifacts, versions, write_json

WORK = Path("data/interim/phase12")
OUT = Path("results/phase12")
HIST = Path("data/interim/mouse_skin/phase2a_recovery/tac1_to_hair_shaft")
PHASE2B = Path("data/interim/mouse_skin/phase2b")
CONFIG = Path("configs/phase12.yaml")


def rho(a, b):
    return float(spearmanr(a, b, nan_policy="omit").statistic)


def separation(time, states):
    return float(
        np.nanmedian(time[states == POPULATIONS[1]]) - np.nanmedian(time[states == POPULATIONS[0]])
    )


def graph(geometry, k, cfg, joint):
    return WeightedNeighborhood(geometry, k, cfg["modality_atac_weight_bounds"], joint)


def diagnostics(geometry, ids, states, historic, roots, cfg):
    ref = {}
    rows = []
    sensitivity = []
    for name in ("matched_rna", "joint"):
        joint = name == "joint"
        model = graph(geometry, cfg["neighbors"], cfg, joint)
        t, coords, valid, _ = model.time(ids.get_loc(roots[0]), cfg["seed"])
        ref[name] = (model, t, coords)
        alt = []
        specs = [(model, cfg["neighbors"], r) for r in roots[1:]]
        specs += [
            (graph(geometry, k, cfg, joint), k, roots[0]) for k in cfg["sensitivity_neighbors"]
        ]
        for g, k, root in specs:
            other, _, _, _ = g.time(ids.get_loc(root), cfg["seed"])
            corr = rho(t, other)
            alt.append(corr)
            sensitivity.append(
                dict(
                    method=name,
                    neighbors=k,
                    root=root,
                    rho_to_primary=corr,
                    endpoint_separation=separation(other, states),
                    finite=int(np.isfinite(other).sum()),
                )
            )
        rows.append(
            dict(
                method=name,
                rho_to_historical=rho(historic, t),
                endpoint_separation=separation(t, states),
                finite=int(valid.sum()),
                graph_components=connected_components(model.graph)[0],
                isolated=int(np.sum(model.graph.getnnz(axis=1) == 0)),
                median_stability=float(np.median(alt)),
                minimum_stability=float(np.min(alt)),
            )
        )
    return ref, rows, sensitivity


def projected(model, geometry, time, cfg, ids):
    t, w, d, s, keep, _ = model.projection(geometry, time, cfg)
    return pd.DataFrame(
        dict(pseudotime=t, atac_weight=w, distance=d, dispersion=s, reliable=keep), index=ids
    )


def compare_projection(train, inputs, depth, ref, folds, reader, cfg, roots, out):
    ids, rna, atac = inputs
    metrics = []
    details = []
    for fold in range(5):
        fit, query = folds != fold, folds == fold
        remnant = ids[fit]
        root = next(r for r in roots if r in remnant)
        emb = Embeddings().fit(rna[fit], atac[fit], depth[fit], remnant, reader, cfg)
        train_geometry = emb.geometry(emb.scores(rna[fit], atac[fit], reader))
        query_geometry = emb.geometry(emb.scores(rna[query], atac[query], reader))
        for name, (_, full_time, _) in ref.items():
            g = graph(train_geometry, cfg["neighbors"], cfg, name == "joint")
            t, _, _, _ = g.time(remnant.get_loc(root), cfg["seed"])
            g.projection(train_geometry, t, cfg, calibration=True)
            mapped = projected(g, query_geometry, t, cfg, ids[query])
            reference = full_time[query]
            error = np.abs(mapped.pseudotime - reference)
            metrics.append(
                dict(
                    method=name,
                    fold=fold,
                    root=root,
                    rho=rho(mapped.pseudotime, reference),
                    mae=float(error.mean()),
                    reliable=float(mapped.reliable.mean()),
                    finite=int(mapped.pseudotime.notna().sum()),
                    query=int(query.sum()),
                )
            )
            details.append(
                mapped.assign(
                    method=name,
                    fold=fold,
                    full_training_dpt=reference,
                    cell_type=train.cell_type[query],
                )
            )
    pd.DataFrame(metrics).to_csv(out / "held_out_projection_metrics.csv", index=False)
    pd.concat(details).to_csv(out / "held_out_projection.csv")
    return metrics


def preservation(root):
    """Stat protected paths without opening measurements. All new writes live under phase12."""
    return {
        str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
        for base in ("data", "results", "reports")
        for p in (root / base).rglob("*")
        if p.is_file() and "phase12" not in p.relative_to(root).parts
    }


def run(root):
    cfg = yaml.safe_load((root / CONFIG).read_text())
    out, work = root / OUT, root / WORK
    out.mkdir(exist_ok=True, parents=True)
    work.mkdir(exist_ok=True, parents=True)
    guard = DownstreamGuard(root)
    previous = preservation(root)
    reader = PairedMeasurements(root)
    train, val = (reader.selected_ids(split) for split in ("train", "validation"))
    if (len(train), len(val)) != (3083, 660):
        raise ValueError("Frozen Workstream 7 cohort differs")
    meta = reader.partitions.loc[train, ["partition", "cell_type"]]
    states = meta.cell_type.to_numpy()
    saved = read_json(root / HIST / "result.json")
    roots = [r["cell_id"] for r in saved["roots_considered"]]
    assert roots[0] == saved["root"]["cell_id"] and all(
        meta.loc[r].cell_type == POPULATIONS[0] for r in roots
    )
    with np.load(root / HIST / "trajectory.npz", allow_pickle=False) as f:
        order = pd.Index(f["ids"]).get_indexer(train)
        if min(order) < 0 or set(f["ids"]) != set(train):
            raise ValueError("Historical trajectory failed frozen ID alignment")
        historical = f["pseudotime"][order]
        distance = cdist(f["scores"][order], f["scores"][order])
        np.fill_diagonal(distance, np.inf)
        historical_nn = nearest(distance, cfg["neighbors"])
        del distance
    assert round(saved["endpoint_separation"], 3) == 0.367
    assert round(saved["median_stability"], 3) == 0.922
    assert round(saved["minimum_stability"], 3) == 0.726
    np.testing.assert_allclose(separation(historical, states), saved["endpoint_separation"])
    with np.load(root / HIST / "training_features.npz", allow_pickle=False) as f:
        selected_hvg = f["feature_ids"][f["keep"]][f["hvg_mask"]]
    historical_targets = sorted(set(selected_hvg) & set(reader.targets))
    folds = (
        pd.read_csv(root / PHASE2B / "reference_folds.csv", index_col="cell_id")
        .loc[train]
        .reference_fold.to_numpy()
    )
    rna, atac = reader.read(train, purpose="fit")
    depth = technical_depth(atac)
    emb = Embeddings().fit(rna, atac, depth, train, reader, cfg)
    scores = emb.scores(rna, atac, reader)
    geometry = emb.geometry(scores)
    ref, metrics, sensitivity = diagnostics(geometry, train, states, historical, roots, cfg)
    metrics.insert(
        0,
        dict(
            method="historical",
            rho_to_historical=1.0,
            finite=3083,
            graph_components=1,
            isolated=0,
            **{
                k: saved[k]
                for k in ("endpoint_separation", "median_stability", "minimum_stability")
            },
        ),
    )
    baseline, joint = (ref[k][1] for k in ("matched_rna", "joint"))
    rank_shift = (rankdata(joint) - rankdata(baseline)) / len(train)
    comparison = meta.assign(
        historical=historical,
        matched_rna=baseline,
        joint=joint,
        atac_weight=ref["joint"][0].atac_weight,
        atac_log_depth=depth[:, 0],
        atac_log_coverage=depth[:, 1],
        joint_minus_matched=joint - baseline,
        rank_shift=rank_shift,
    )
    comparison.to_csv(out / "training_pseudotime.csv")
    markers = ["Wnt3", "Krt31", "Krt32", "Krt33a", "Krt86"]
    marker_expression = measured_outcomes(rna, reader.genes, markers)
    pd.DataFrame(
        [
            {"method": method, "marker": marker, "rho": rho(comparison[method], values)}
            for method in ("historical", "matched_rna", "joint")
            for marker, values in zip(markers, marker_expression.T, strict=True)
        ]
    ).to_csv(out / "terminal_marker_associations.csv", index=False)
    comparison.assign(abs_rank_shift=np.abs(rank_shift)).nlargest(30, "abs_rank_shift").to_csv(
        out / "largest_rank_changes.csv"
    )
    comparison.groupby("cell_type").quantile(
        [0.05, 0.25, 0.50, 0.75, 0.95], numeric_only=True
    ).to_csv(out / "pseudotime_by_state.csv")
    pd.DataFrame(metrics).to_csv(out / "trajectory_metrics.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "trajectory_sensitivity.csv", index=False)
    pd.DataFrame(
        dict(
            component=np.arange(1, 1 + len(emb.keep)),
            retained=emb.keep,
            log_depth_rho=emb.depth_rho[:, 0],
            log_coverage_rho=emb.depth_rho[:, 1],
        )
    ).to_csv(out / "lsi_depth.csv", index=False)
    state = KMeans(cfg["rna_state_clusters"], random_state=cfg["seed"], n_init=10).fit_predict(
        scores[0]
    )
    perm = derangement(state, np.arange(len(train)), cfg["permutation_seed"])
    root_index = train.get_loc(roots[0])
    controls = {}
    for name, geo in {
        "all_lsi": emb.geometry(scores, all_lsi=True),
        "within_rna_state_permuted_atac": (geometry[0], geometry[1][perm]),
    }.items():
        t, _, _, _ = graph(geo, cfg["neighbors"], cfg, True).time(root_index, cfg["seed"])
        controls[name] = dict(
            rho_to_matched=rho(t, baseline),
            rho_to_joint=rho(t, joint),
            separation=separation(t, states),
        )
    pd.DataFrame(dict(cell_id=train, permuted_atac_cell_id=train[perm], rna_state=state)).to_csv(
        work / "trajectory_permutation.csv", index=False
    )
    neighbors = [historical_nn, ref["matched_rna"][0].indices, ref["joint"][0].indices]
    overlap = {}
    for i, j, label in (
        (0, 1, "historical_matched"),
        (0, 2, "historical_joint"),
        (1, 2, "matched_joint"),
    ):
        share = [
            len(set(a) & set(b)) / len(a) for a, b in zip(neighbors[i], neighbors[j], strict=True)
        ]
        overlap[label] = dict(mean=float(np.mean(share)), median=float(np.median(share)))
    heldout = compare_projection(
        meta, (train, rna, atac), depth, ref, folds, reader, cfg, roots, out
    )
    for g, t, _ in ref.values():
        g.projection(geometry, t, cfg, calibration=True)
    with (work / "projection_state.pkl").open("wb") as f:
        pickle.dump((emb, ref), f, protocol=5)
    write_json(
        work / "trajectory_freeze.json",
        dict(
            train_ids=train.tolist(),
            validation_ids=val.tolist(),
            roots=roots,
            counts_access=list(reader.log),
            config=cfg,
            artifacts=artifacts(
                root, [work / "projection_state.pkl", out / "training_pseudotime.csv"]
            ),
        ),
    )
    reader.frozen = guard.frozen = True
    val_rna, val_atac = reader.read(val, purpose="frozen_validation_projection")
    val_geometry = emb.geometry(emb.scores(val_rna, val_atac, reader))
    mapping = {}
    for name, (g, t, _) in ref.items():
        output = projected(g, val_geometry, t, cfg, val)
        pd.testing.assert_frame_equal(output, projected(g, val_geometry, t, cfg, val))
        output.assign(cell_type=reader.partitions.loc[val].cell_type).to_csv(
            out / f"{name}_validation_pseudotime.csv"
        )
        mapping[name] = dict(
            finite=int(output.pseudotime.notna().sum()),
            reliable=int(output.reliable.sum()),
            mean_dispersion=float(output.dispersion.mean()),
            distance_threshold=g.distance_threshold,
        )
    limits = cfg["suitability"]
    joint_metrics = next(m for m in metrics if m["method"] == "joint")
    h = [r for r in heldout if r["method"] == "joint"]
    checks = {
        "root_component": joint_metrics["finite"] / len(train) >= limits["minimum_root_component"],
        "separation": joint_metrics["endpoint_separation"] >= limits["minimum_endpoint_separation"],
        "stability": joint_metrics["median_stability"] >= limits["minimum_median_stability"]
        and joint_metrics["minimum_stability"] >= limits["minimum_worst_stability"],
        "heldout_accuracy": all(
            r["finite"] == r["query"]
            and r["rho"] >= limits["minimum_projection_rho"]
            and r["mae"] <= limits["maximum_projection_mae"]
            for r in h
        ),
        "neighbor_support": all(r["reliable"] >= limits["minimum_reliable_fraction"] for r in h)
        and mapping["joint"]["reliable"] / len(val) >= limits["minimum_reliable_fraction"],
        "finite_validation": mapping["joint"]["finite"] == len(val),
    }
    difference = {
        outcome: {
            cov: rho(comparison[outcome], comparison[cov])
            for cov in ("atac_log_depth", "atac_log_coverage")
        }
        for outcome in ("atac_weight", "rank_shift", "joint_minus_matched")
    }
    depth_by_state = [
        dict(cell_type=state, outcome=outcome, covariate=cov, rho=rho(group[outcome], group[cov]))
        for state, group in comparison.groupby("cell_type")
        for outcome in difference
        for cov in difference[outcome]
    ]
    pd.DataFrame(depth_by_state).to_csv(out / "depth_by_state.csv", index=False)
    write_json(
        out / "trajectory_result.json",
        dict(
            trajectory_gate=all(checks.values()),
            checks=checks,
            historical_target_hvgs=historical_targets,
            rho_matched_joint=rho(baseline, joint),
            median_absolute_rank_shift=float(np.median(abs(rank_shift))),
            p95_absolute_rank_shift=float(np.quantile(abs(rank_shift), 0.95)),
            overlap=overlap,
            depth_associations=difference,
            controls=controls,
            validation=mapping,
            root=roots[0],
            counts_access=reader.log,
            blocked_test_opens=guard.blocked,
        ),
    )
    if previous != preservation(root) or guard.blocked:
        raise ValueError("Historical artifact changed or guarded access was attempted")
    write_json(
        out / "downstream_status.json",
        dict(
            status="eligible_for_target_construction"
            if all(checks.values())
            else "skipped_trajectory_gate",
            failed_checks=[name for name, passed in checks.items() if not passed],
            joint_targets_created=False,
            models_fit=0,
        ),
    )
    write_json(
        work / "experiment_manifest.json",
        dict(
            config=cfg,
            versions=versions(),
            historical_files_stat_checked=len(previous),
            protocol="training-fit weighted neighborhoods and frozen interpolation",
            paired_matrix_file_stats={
                str(p.relative_to(root)): previous[str(p.relative_to(root))]
                for p in (reader.rna, reader.atac)
            },
            inputs=artifacts(
                root,
                [
                    root / CONFIG,
                    root / HIST / "result.json",
                    root / HIST / "trajectory.npz",
                    root / HIST / "training_features.npz",
                    root / PHASE2B / "reference_folds.csv",
                    root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
                    root / PHASE2B / "selected_genes.csv",
                ],
            ),
            code=artifacts(
                root,
                [
                    root / "src/cisreg/phase12.py",
                    root / "src/cisreg/analysis/phase12_trajectory.py",
                ],
            ),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.root.resolve())


if __name__ == "__main__":
    main()

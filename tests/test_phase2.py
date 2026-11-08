"""Leakage, scientific gate, graph, projection and target arithmetic tests for Phase 2."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cisreg.analysis.lineage import branch_support, primary_branch_mask, training_graph
from cisreg.analysis.target_diagnostics import (
    circularity_diagnostics,
    gene_candidates,
    support_summary,
)
from cisreg.analysis.targets import KernelReference, construct_targets
from cisreg.analysis.trajectory import (
    PseudotimeProjector,
    candidate_roots,
    fit_dpt,
    normalize_pseudotime,
    standardized_marker_scores,
    trajectory_gate,
)
from cisreg.data.splits import CANDIDATE_POPULATIONS, make_partitions, validate_partitions
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.phase2 import PartitionReader, freeze_partitions


@pytest.fixture
def population_obs():
    n = 300
    return pd.DataFrame(
        {
            "cell_type": np.tile(CANDIDATE_POPULATIONS, 60),
            "split": "inherited",
            "donor": np.repeat(np.arange(30), 10),
        },
        index=[f"c{i:04}" for i in range(n)],
    )


def test_metadata_splits_are_disjoint_reproducible_and_frozen(population_obs, tmp_path):
    a = make_partitions(population_obs)
    b = make_partitions(population_obs.iloc[::-1])
    assert a.partition.equals(b.partition)
    assert set(a.partition) == {"train", "validation", "test"}
    assert a.partition.value_counts().to_dict() == {"train": 210, "validation": 45, "test": 45}
    assert "inherited_split" in a
    assert validate_partitions(a)
    config = {"seed": 42, "split": {"group_key": None}}
    path = tmp_path / "partitions.csv"
    first = freeze_partitions(population_obs, config, path)
    again = freeze_partitions(population_obs, config, path)
    assert first.partition.equals(again.partition)
    altered = pd.read_csv(path, index_col="cell_id")
    altered.iloc[0, altered.columns.get_loc("partition")] = "changed"
    altered.to_csv(path)
    with pytest.raises(ValueError, match="frozen"):
        freeze_partitions(population_obs, config, path)


def test_biological_groups_are_not_split(population_obs):
    frame = make_partitions(population_obs, group_key="donor")
    assert frame.groupby("donor").partition.nunique().max() == 1
    assert validate_partitions(frame, group_key="donor")
    broken = population_obs.copy()
    broken.iloc[0, broken.columns.get_loc("donor")] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        make_partitions(broken, group_key="donor")
    with pytest.raises(ValueError, match="Missing"):
        make_partitions(broken, group_key="not_a_group")


def test_partition_reader_rejects_heldout_fit_and_unfrozen_test(tmp_path):
    import anndata as ad

    path = tmp_path / "counts.h5ad"
    obj = ad.AnnData(sparse.eye(6, format="csr", dtype=np.float32))
    obj.obs_names = [f"c{i}" for i in range(6)]
    obj.layers["counts"] = obj.X.copy()
    obj.write_h5ad(path)
    cells = pd.DataFrame(
        {"partition": ["train"] * 3 + ["validation"] * 2 + ["test"]}, index=obj.obs_names
    )
    reader = PartitionReader(path, obj.obs_names, cells)
    assert sparse.issparse(reader.read(["c2", "c0"], "fit"))
    with pytest.raises(ValueError, match="Training-only"):
        reader.read(["c4"], "fit")
    with pytest.raises(ValueError, match="before"):
        reader.read(["c5"], "projection")
    reader.training_frozen = True
    assert reader.read(["c5"], "projection").shape == (1, 6)
    with pytest.raises(ValueError, match="Training-only"):
        reader.read(["c5"], "reference_fit")


def test_training_rna_features_and_adversarial_heldout_changes():
    rng = np.random.default_rng(4)
    counts = sparse.csr_matrix(rng.poisson(0.6, (100, 80)).astype(np.float32))
    genes = [f"g{i}" for i in range(80)]
    a = TrainingRNAFeatures(n_hvg=40, n_components=5, excluded_genes=["g0"]).fit(
        counts[:80], genes, [f"c{i}" for i in range(80)]
    )
    old = a.transformer_.pca_.components_.copy()
    training_scores = a.transform(counts[:80], genes)
    trajectory_before = fit_dpt(training_graph(training_scores), 0)[0]
    a.transform(counts[80:], genes)
    changed = counts[80:].copy()
    changed.data *= 100
    a.transform(changed, genes)
    assert np.array_equal(old, a.transformer_.pca_.components_)
    trajectory_after = fit_dpt(training_graph(a.transform(counts[:80], genes)), 0)[0]
    assert np.allclose(trajectory_before, trajectory_after, atol=1e-6, equal_nan=True)
    assert "g0" not in a.transformer_.feature_ids_
    assert a.transform(counts[80:], genes).shape == (20, 5)
    b = TrainingRNAFeatures(n_hvg=40, n_components=5, excluded_genes=["g0"]).fit(
        counts[:80], genes, [f"c{i}" for i in range(80)]
    )
    assert np.allclose(a.transformer_.pca_.components_, b.transformer_.pca_.components_)


def test_absorption_branch_support_and_ambiguity():
    # Hair endpoint -- TAC -- IRS endpoint; symmetric TAC is ambiguous.
    graph = sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    labels = ["Hair Shaft-cuticle.cortex", "TAC-1", "IRS"]
    support, components = branch_support(graph, labels)
    assert np.allclose(support[1], [0.5, 0.5, 0])
    assert len(set(components)) == 1
    mask = primary_branch_mask(labels, {15: support, 30: support, 50: support})
    assert mask.tolist() == [True, False, False]
    isolated = sparse.block_diag([graph, sparse.csr_matrix((1, 1))], format="csr")
    p, _ = branch_support(isolated, labels + ["TAC-2"])
    assert np.isnan(p[-1]).all()


def test_diffusion_training_reproducibility_and_disconnected_assignment():
    rng = np.random.default_rng(4)
    scores = np.column_stack([np.linspace(0, 1, 80), rng.normal(0, 0.01, 80)]).astype(np.float32)
    graph = training_graph(scores, n_neighbors=10)
    a, _, _, _ = fit_dpt(graph, 0)
    b, _, _, _ = fit_dpt(graph, 0)
    assert np.allclose(a, b, atol=1e-5)
    assert a.min() == 0 and a.max() == 1
    # Force a verified disconnection without changing either component's RNA scores.
    graph.obsp["connectivities"] = sparse.block_diag(
        [graph.obsp["connectivities"][:40, :40], graph.obsp["connectivities"][40:, 40:]],
        format="csr",
    )
    t, _, mask, _ = fit_dpt(graph, 0)
    assert np.isnan(t[~mask]).all()
    t, scale = normalize_pseudotime([2, 3, np.inf, 4])
    assert np.allclose(t[[0, 1, 3]], [0, 0.5, 1]) and np.isnan(t[2])
    assert scale == {"lower": 2.0, "upper": 4.0}


def test_biological_root_selection_is_marker_driven():
    scores = np.column_stack([np.arange(40), np.zeros(40)])
    markers = pd.DataFrame(
        {
            "Dlx3": np.r_[np.ones(20) * 3, np.ones(20)],
            "Shh": np.r_[np.ones(20) * 2, np.zeros(20)],
            "Wnt3": np.arange(40),
            "Krt31": np.arange(40),
        }
    )
    module = standardized_marker_scores(markers)
    labels = ["TAC-1"] * 20 + ["TAC-2"] * 20
    roots, chosen = candidate_roots(scores, labels, [f"c{i}" for i in range(40)], module)
    assert chosen["population"] == "TAC-1" and chosen["kind"] == "medoid"
    assert len(roots) == 6


def test_prespecified_gate_blocks_instability_and_direction():
    n = 240
    t = np.linspace(0, 1, n)
    labels = ["TAC-1"] * 120 + ["Hair Shaft-cuticle.cortex"] * 120
    markers = pd.DataFrame({"Wnt3": t, "Krt31": t})
    modules = pd.DataFrame({"terminal_score": t})
    correlations = pd.DataFrame(
        {"comparable": [True, True], "spearman": [0.95, 0.9], "direction_agrees": [True, True]}
    )
    config = {
        "minimum_population_cells": 100,
        "minimum_root_component_fraction": 0.9,
        "minimum_population_separation": 0.15,
        "minimum_module_rho": 0.5,
        "minimum_marker_rho": 0.3,
        "minimum_median_stability": 0.8,
        "minimum_stability": 0.6,
    }
    root = {"population": "TAC-1"}
    assert trajectory_gate(t, labels, root, markers, modules, correlations, config)["passed"]
    correlations.loc[0, "spearman"] = -0.1
    correlations.loc[0, "direction_agrees"] = False
    gate = trajectory_gate(t, labels, root, markers, modules, correlations, config)
    assert not gate["passed"]
    assert not gate["checks"]["root_direction_agreement"]


def test_projection_uses_training_values_and_detects_far_queries():
    scores = np.linspace(0, 1, 80)[:, None]
    projector = PseudotimeProjector().fit(scores, scores.ravel(), [f"c{i}" for i in range(80)])
    a = projector.transform(np.array([[0.5], [20.0]]))
    assert abs(a.pseudotime.iloc[0] - 0.5) < 0.02
    assert not a.projection_reliable.iloc[1]
    assert a.pseudotime.between(0, 1).all()
    before = projector.times_.copy()
    projector.transform(np.array([[1000.0]]))
    assert np.array_equal(before, projector.times_)


@pytest.fixture
def reference_fixture():
    n = 1000
    time = np.linspace(0, 1, n)
    cells = pd.DataFrame(
        {
            "partition": "train",
            "cell_type": np.where(np.arange(n) % 2, "TAC-1", "Hair Shaft-cuticle.cortex"),
            "pseudotime": time,
            "branch": "hair",
            "eligible": True,
            "exclusion_reason": "",
        },
        index=[f"c{i}" for i in range(n)],
    )
    x = np.column_stack([time, 2 * time, np.zeros(n)])
    return cells, x


def test_kernel_reference_support_zero_values_boundaries_and_branch(reference_fixture):
    cells, x = reference_fixture
    model = KernelReference().fit(cells, sparse.csr_matrix(x), ["g1", "g2", "off"])
    support, future, expressing, _ = model.predict(
        [0.4, 0.95, 0.4], ["hair", "hair", "other"], delta=0.1
    )
    assert support.supported.tolist() == [True, False, False]
    assert support.unsupported_reason.iloc[1] == "outside_reference_coverage"
    assert support.unsupported_reason.iloc[2] == "incompatible_branch"
    assert np.allclose(future[0], [0.5, 1, 0], atol=1e-4)
    assert expressing[0, 2] == 0  # Real zeros support a zero expression estimate.
    bad = cells.copy()
    bad.iloc[0, bad.columns.get_loc("partition")] = "test"
    with pytest.raises(ValueError, match="training"):
        KernelReference().fit(bad, x, ["a", "b", "c"])
    bad = cells.copy()
    bad.iloc[0, bad.columns.get_loc("branch")] = "different"
    with pytest.raises(ValueError, match="mix"):
        KernelReference().fit(bad, x, ["a", "b", "c"])


def test_crossfit_references_self_exclusion_leakage_and_arithmetic(reference_fixture):
    cells, x = reference_fixture
    cells = cells.copy()
    cells.loc[cells.index[-100:], "partition"] = "validation"
    cells.loc[cells.index[-50:], "partition"] = "test"
    table, models, ledger, folds = construct_targets(cells, x, ["g1", "g2", "off"])
    assert set(folds.unique()) == set(range(5))
    for entry in ledger:
        assert not set(entry["reference_ids"]) & set(entry["excluded_query_ids"])
        assert set(cells.loc[entry["reference_ids"], "partition"]) == {"train"}
    changed = x.copy()
    changed[-100:] += 10_000
    _, models2, _, _ = construct_targets(cells, changed, ["g1", "g2", "off"])
    for fold in models:
        assert np.array_equal(models[fold].expression_, models2[fold].expression_)
        assert np.array_equal(models[fold].times_, models2[fold].times_)
    # Perturb a whole query fold: its own fitted references must remain unchanged.
    fold0 = cells.index.get_indexer(folds.index[folds.eq(0)])
    changed = x.copy()
    changed[fold0] += 50
    _, models3, _, _ = construct_targets(cells, changed, ["g1", "g2", "off"])
    assert np.array_equal(models[0].expression_, models3[0].expression_)
    valid = table.supported
    assert np.isfinite(table.loc[valid, ["future_expression", "delta_expression"]]).all().all()
    assert np.allclose(
        table.loc[valid, "delta_expression"],
        table.loc[valid, "future_expression"] - table.loc[valid, "current_expression"],
    )
    assert table.loc[~valid, "future_expression"].isna().all()
    assert table.loc[~valid, "unsupported_reason"].ne("").all()
    support = support_summary(table)
    assert support.loc[support.partition.eq("test"), "future_variance"].isna().all()
    diagnostic = circularity_diagnostics(table, models)
    assert not diagnostic["conditional_ATAC_information_claim_supported"]
    assert diagnostic["genes"]["g1"]["construction_identity_future_max_error"] < 1e-12


def test_gene_selection_unchanged_by_heldout_outcomes():
    rng = np.random.default_rng(3)
    times = np.linspace(0, 1, 400)
    x = sparse.csr_matrix(rng.poisson(1 + times[:, None] * np.arange(1, 11)).astype(float))
    genes = ["Wnt3", "mt-test", "Rpl1", *[f"g{i}" for i in range(7)]]
    config = {
        "minimum_detection_rate": 0.05,
        "minimum_expressing_cells": 50,
        "minimum_amplitude": 0.25,
        "maximum_candidates": 50,
    }
    a, _ = gene_candidates(x[:300], genes, times[:300], config)
    # Held-out rows cannot enter this API because the runner slices training first.
    changed = x.copy()
    changed.data[changed.indptr[300] :] *= 100
    b, _ = gene_candidates(changed[:300], genes, times[:300], config)
    pd.testing.assert_frame_equal(a, b)
    assert not a.loc[a.gene_id.isin(["mt-test", "Rpl1"]), "eligible"].any()


def test_training_only_targets_and_unused_categorical_levels(reference_fixture, tmp_path):
    """Gene selection/sensitivity construct training-only OOF labels before held-out queries."""
    cells, x = reference_fixture
    cells["cell_type"] = pd.Categorical(
        cells.cell_type, categories=["TAC-1", "Hair Shaft-cuticle.cortex", "unused"]
    )
    table, models, ledger, _ = construct_targets(cells, sparse.csr_matrix(x), ["a", "b", "off"])
    assert len(table) == len(cells) * 3 * 3
    assert table.reference_fold.between(0, 4).all()
    assert table.loc[table.supported & table.gene_id.eq("off"), "future_expression"].eq(0).all()
    path = tmp_path / "targets.parquet"
    table.to_parquet(path, compression="zstd", index=False)
    restored = pd.read_parquet(path)
    pd.testing.assert_frame_equal(table, restored)
    for entry in ledger:
        assert not set(entry["reference_ids"]) & set(entry["excluded_query_ids"])
    assert -1 in models


def test_frozen_nullable_identifiers_survive_csv_roundtrip(population_obs, tmp_path):
    obs = population_obs.copy()
    obs.index = pd.Index(pd.array(obs.index, dtype="string"))
    config = {"seed": 42, "split": {"group_key": None}}
    path = tmp_path / "partitions.csv"
    a = freeze_partitions(obs, config, path)
    b = freeze_partitions(obs, config, path)
    assert a.partition.equals(b.partition)

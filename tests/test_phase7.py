"""Regulatory linking and the matched comparison controls."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cisreg.analysis.phase4_genomics import cis_mapping, parse_peaks
from cisreg.analysis.phase7_outputs import metric_tables
from cisreg.data.phase7_inputs import local_matrices
from cisreg.features.phase7_links import (
    Coaccessibility,
    combine,
    matched_peaks,
    permuted_blocks,
    ranked_links,
)


def test_cis_candidates_keep_alternative_tss_and_window_boundaries():
    peaks = parse_peaks(
        [
            "chr1:998000-998001",
            "chr1:1499999-1500001",
            "chr1:1750000-1750002",
            "chr1:1749999-1750001",
            "chr2:1500000-1500002",
        ]
    )
    tss = pd.DataFrame(
        {
            "gene_id": ["gene", "gene"],
            "annotation_gene_id": ["G", "G"],
            "chrom": ["chr1", "chr1"],
            "strand": ["-", "-"],
            "tss0": [1000000, 1500000],
        }
    )
    mapping, summary, _ = cis_mapping(
        peaks,
        tss,
        ["gene"],
        {"chr1": 2000000, "chr2": 2000000},
        {"promoter_flank": 2000, "distal_distance": 250000},
    )
    assert summary.n_TSS.item() == 2
    np.testing.assert_array_equal(mapping["gene"]["promoter"], [0, 1])
    np.testing.assert_array_equal(mapping["gene"]["distal"], [3])


def link_fixture():
    group = np.repeat(np.arange(10), 8)
    x = np.column_stack([group < 5, group < 5, group >= 5, np.arange(80) == 0])
    lsi = np.column_stack([np.zeros(80), group, group**2])
    config = {
        "neighborhood_size": 8,
        "neighborhood_seed": 23,
        "minimum_cells": 10,
        "minimum_neighborhoods": 3,
        "distance_scale_bp": 100000,
        "minimum_correlation": 0.2,
    }
    return x, lsi, np.zeros((80, 2)), config


def test_coaccess_uses_only_fitting_rows_and_keeps_signed_scores():
    x, lsi, depth, config = link_fixture()
    names = np.array(["promoter", "positive", "inverse", "rare"])
    kept = np.ones(len(x), dtype=bool)
    heldout_counts = np.vstack([x, np.ones((8, x.shape[1]), dtype=bool)])
    heldout_lsi = np.vstack([lsi, np.full((8, lsi.shape[1]), 1e5)])
    kept = np.r_[kept, np.zeros(8, dtype=bool)]
    original = Coaccessibility(sparse.csr_matrix(x), lsi, depth, config)
    isolated = Coaccessibility(
        sparse.csr_matrix(heldout_counts[kept]), heldout_lsi[kept], depth, config
    )
    args = ([0], [1, 2, 3], np.array([100, 5000, 50000, 70000]), names)
    table, covered = original.score(*args)
    pd.testing.assert_frame_equal(table, isolated.score(*args)[0])
    assert covered == 1
    np.testing.assert_array_equal(np.bincount(original.groups), [8] * 10)
    assert table.loc[0, "coaccess_correlation"] == pytest.approx(1)
    assert table.loc[1, "coaccess_correlation"] == pytest.approx(-1)
    assert pd.isna(table.loc[2, "coaccess_correlation"])
    assert ranked_links(table, names, 2, 0.2).peak_position.tolist() == [1]
    uncovered, n = original.score([3], [1], args[2], names)
    assert n == 0 and uncovered.coaccess_score.isna().all()
    with pytest.raises(ValueError, match="identical fitting rows"):
        Coaccessibility(sparse.csr_matrix(x[1:]), lsi, depth, config)


def test_matched_random_peaks_are_local_unique_and_repeatable():
    choices = pd.DataFrame(
        {
            "peak_position": [1, 2, 3, 4, 5, 6],
            "match_eligible": [True] * 5 + [False],
            "detected_cells": [100, 10, 98, 11, 80, 100],
            "detected_neighborhoods": [30, 8, 29, 8, 20, 30],
            "mean_raw_count": [0.1, 0.01, 0.098, 0.011, 0.08, 0.1],
            "tss_distance_bp": [25000, 85000, 25000, 85000, 85000, 25000],
        }
    )
    links, cost = matched_peaks(choices, [1, 2], seed=4, jitter=0)
    assert links == [3, 4] and len(cost) == 2
    assert matched_peaks(choices, [1, 2], seed=4, jitter=0) == (links, cost)
    assert matched_peaks(choices, [], seed=4, jitter=0) == ([], [])


def test_permutation_fits_only_training_states_and_respects_each_block():
    fit = np.r_[np.arange(10) / 10, 10 + np.arange(10) / 10][:, None]
    query = np.array([0.1, 0.2, 10.1, 10.2])[:, None]
    args = {"n_states": 2, "state_seed": 17, "seeds": [6, 9]}
    states, labels, permutations = permuted_blocks(fit, [query], **args)
    refit, _, moved = permuted_blocks(fit, [query + 20], **args)
    np.testing.assert_array_equal(states.cluster_centers_, refit.cluster_centers_)
    for seed, sources in permutations.items():
        np.testing.assert_array_equal(sources[0], moved[seed][0])
        for group, source in zip(labels, sources, strict=True):
            np.testing.assert_array_equal(np.sort(source), np.arange(len(group)))
            np.testing.assert_array_equal(group[source], group)


def test_feature_construction_retains_promoter_and_empty_distal_falls_back():
    pcs = np.array([[1, 2], [3, 4]])
    promoter = np.array([[8], [9]])
    distal = np.array([[1, 2], [4, 10]])
    np.testing.assert_allclose(
        combine(pcs, promoter, distal, use_promoter=True, weights=[1, 2]),
        [[1, 2, 8, 5 / 3], [3, 4, 9, 8]],
    )
    np.testing.assert_array_equal(combine(pcs, promoter, distal[:, :0], use_promoter=False), pcs)
    np.testing.assert_array_equal(
        combine(pcs, promoter, distal[:, :0], use_promoter=True),
        np.column_stack([pcs, promoter]),
    )
    with pytest.raises(ValueError, match="align"):
        combine(pcs, promoter[1:], distal, use_promoter=False)


def test_aggregate_controls_share_link_weights_and_promoter_columns():
    cols = sparse.csr_matrix([[1, 2, 3, 6], [4, 7, 8, 10]])
    pcs, promoter, depth = np.array([[0], [1]]), np.array([[8], [9]]), np.ones((2, 4))
    spec = {
        "original": [0, 1],
        "count_matched": [0, 1],
        "revised": [0, 1],
        "random": {401: [2, 3]},
        "weights": [1.0, 2.0],
    }
    designs = local_matrices(pcs, cols, promoter, depth, spec, {503: [1, 0]})
    np.testing.assert_allclose(designs["D-aggregate-random-401"][:, -1], [5, 28 / 3])
    np.testing.assert_allclose(
        designs["D-aggregate-permuted-503"][:, -1], designs["D-aggregate"][::-1, -1]
    )
    for model in ["PD-aggregate", "PD-aggregate-random-401", "PD-aggregate-permuted-503"]:
        np.testing.assert_array_equal(designs[model][:, :2], np.column_stack([pcs, promoter]))


def test_performance_gains_pair_the_same_seed_and_preserve_negative_r2(tmp_path):
    rows = []
    for seed in [-1, 11, 23]:
        for gene, offset in [("a", 0.0), ("b", 0.1)]:
            rna = {-1: 0.3, 11: 0.4, 23: 0.2}[seed] + offset
            for model, r2 in [
                ("RNA", rna),
                ("D-original", -0.4),
                ("D-revised", -0.1),
                ("D-random-7", 0.0),
                ("D-random-13", 0.1),
            ]:
                rows.append(
                    {
                        "gene_id": gene,
                        "model": model,
                        "seed": seed,
                        "r2": r2,
                        "mse": 1 - r2,
                    }
                )
    frame = pd.DataFrame(rows)
    summary = metric_tables(frame[frame.seed.eq(-1)], frame[frame.seed.ge(0)], {"tables": tmp_path})
    mlp = summary[summary.estimator.eq("MLP")].set_index("family")
    assert mlp.loc["D-revised", "mean_r2"] == pytest.approx(-0.1)
    assert mlp.loc["D-revised", "delta_vs_original"] == pytest.approx(0.3)
    assert mlp.loc["D-revised", "delta_vs_rna"] == pytest.approx(-0.45)
    assert mlp.loc["D-random", "n_full_runs"] == 4

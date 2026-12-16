"""Leakage and numerical regression tests specific to observed temporal endpoints."""

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cisreg.temporal_forecasting.data import (
    accumulate,
    align,
    barcode_positions,
    count_source,
    geo_catalog,
    verify_fields,
)
from cisreg.temporal_forecasting.features import (
    Cohort,
    FeatureMap,
    Genome,
    Profile,
    Transition,
    select_targets,
)
from cisreg.temporal_forecasting.models import (
    Design,
    ForecastFit,
    candidates,
    fold_pairs,
    grouped_fit,
    remap,
)


def test_strict_barcode_align_and_same_library_suffix_reindex():
    one = "ACGT" * 4
    two = "A" * 16
    a, b = align([f"{one}-2", f"{two}-2"], [f"{two}-2", f"{one}-2"])
    assert a.tolist() == [0, 1] and b.tolist() == [1, 0]
    mapped, kind = barcode_positions(
        pd.Index([f"{one}-1", f"{two}-1"]), pd.Index([f"{two}-3", f"{one}-3"])
    )
    assert mapped.tolist() == [1, 0] and kind == "within_library_barcode_sequence"
    with pytest.raises(ValueError):
        barcode_positions(pd.Index([f"{one}-1", f"{one}-2"]), pd.Index([f"{one}-3"]))
    with pytest.raises(ValueError, match="Duplicated"):
        align([one, one], [one])


def test_donor_and_time_metadata():
    row = {
        "title": "Multiome GEX  library from CD34+ HSPC donor 123 at Day 7",
        "supplementary": ["ftp://x/GSM1_SRTP00001_filtered_feature_bc_matrix.h5"],
    }
    assert geo_catalog({"GSM1": row})["123", 7]["library"] == "SRTP00001"
    verify_fields(pd.DataFrame({"donor": ["donor 123"], "day": ["day 7"]}), "123", 7)
    with pytest.raises(ValueError, match="timepoint"):
        verify_fields(pd.DataFrame({"timepoint": ["day 3"]}), "123", 7)
    with pytest.raises(ValueError, match="donor"):
        verify_fields(pd.DataFrame({"donor_id": ["456"]}), "123", 7)


def test_pseudobulk_sums_and_rejects_fractional_layers(tmp_path):
    x = sparse.csr_matrix([[0, 1, 0], [4, 0, 6], [2, 0, 3], [0, 9, 0]])
    sums, detected, depths, nonzeros, max_count = accumulate(
        x,
        np.array([3, 0, 1]),
        {"all": np.ones(3, dtype=bool), "state": np.array([True, False, True])},
    )
    assert sums.tolist() == [[4, 10, 6], [4, 9, 6]]
    assert detected.tolist() == [[1, 2, 1], [1, 1, 1]]
    assert depths.tolist() == [9, 1, 10] and nonzeros.tolist() == [1, 1, 2] and max_count == 9
    with pytest.raises(ValueError, match="Transformed"):
        accumulate(x / 7, np.array([1]), {"all": np.ones(1, dtype=bool)})
    with h5py.File(tmp_path / "transformed.h5", "w") as f:
        f.create_dataset("X", data=np.array([[0.13, 0.15]]))
        with pytest.raises(ValueError, match="No raw-count"):
            count_source(f)


@pytest.fixture
def cohort():
    rng = np.random.default_rng(41)
    c = Cohort.__new__(Cohort)
    c.scale_by_cells = False
    c.ids = {
        "rna": pd.Index(["a", "b", "c", "d", "e", "f"]),
        "atac": pd.Index([f"chr1:{i}-{i + 20}" for i in range(0, 700, 25)]),
    }
    c.profiles = {}
    for d in "abcd":
        for t in (2, 3, 7):
            counts = rng.integers(1, 40, size=len(c.ids["atac"]))
            c.profiles[d, t] = Profile(
                250,
                rng.normal(size=6),
                np.ones(6),
                counts.astype(float),
                float(counts.sum()),
                rng.normal(size=3),
                np.array([0.4, 0.6]),
            )
    genome = Genome(
        c.ids["atac"],
        {
            "a": ("chr1", "+", 60, "ENSG1", "ENST1", "protein_coding"),
            "b": ("chr1", "-", 120, "ENSG2", "ENST2", "protein_coding"),
        },
    )
    cfg = {
        "panel": ["a", "b"],
        "rna_context_max_genes": 10,
        "atac_global_max_peaks": 4,
        "control_seeds": [503, 521],
        "promoter_bp": 20,
        "distal_bp": 100,
        "local_min_positive_correlation": 0.1,
        "local_max_distal_peaks": 3,
        "atac_scale": 1000,
        "min_training_detection": 0.005,
        "min_training_donor_fraction": 0.67,
        "min_training_change_sd": 0.02,
        "expanded_max_genes": 4,
        "ridge_mse_penalties": [0.5, 2.0, 8.0, 32.0],
        "atac_penalty_ratios": [1.0, 10.0, 100.0, None],
        "residual_strengths": [0.0, 0.5, 1.0],
        "residual_mse_penalty": 8.0,
        "residual_baseline_penalty": 8.0,
    }
    rows = [Transition(d, t, u) for d in "abcd" for t, u in ((2, 3), (3, 7))]
    return c, genome, cfg, rows


def test_future_only_perturbation_does_not_enter_features_or_selection(cohort):
    data, genome, cfg, rows = cohort
    train = [r for r in rows if r.donor != "d"]
    test = [Transition("d", 2, 3)]
    genes, _ = select_targets(data, train, genome, "original", cfg)
    before = FeatureMap(data, genome, train, genes, cfg).transform(test)
    earlier, later = data.outcomes(test, genes)
    old = data.profiles["d", 3]
    data.profiles["d", 3] = Profile(
        999,
        old.rna * 1000,
        old.detection * 0,
        old.atac[::-1] * 1000,
        old.total_atac * 2,
        old.depth * 2,
        old.composition[::-1],
    )
    newgenes, _ = select_targets(data, train, genome, "original", cfg)
    after = FeatureMap(data, genome, train, newgenes, cfg).transform(test)
    now_earlier, now_later = data.outcomes(test, genes)
    assert np.array_equal(genes, newgenes)
    assert np.array_equal(earlier, now_earlier)
    assert not np.array_equal(later, now_later)
    for key in before:
        assert np.array_equal(before[key], after[key]), key


def test_block_zero_limit_and_crossfit_donor_exclusion(cohort):
    data, genome, cfg, rows = cohort
    folds = list(fold_pairs(rows))
    assert len(folds) == 4 and len(list(fold_pairs(rows, 2))) == 6
    train, test = folds[0]
    genes, _ = select_targets(data, train, genome, "original", cfg)
    fit = ForecastFit(data, genome, train, genes, cfg)
    rna, _ = fit.predict(Design("rna_depth"), test, (8.0, 1.0, 0.0, 2))
    zero, _ = fit.predict(Design("block_global", "global", block=True), test, (8.0, None, 0.0, 2))
    residual_zero, _ = fit.predict(
        Design("residual_global", "global", residual=True), test, (8.0, 1.0, 0.0, 2)
    )
    assert np.allclose(rna, zero) and np.allclose(rna, residual_zero)
    residual, audit = fit.cross_fit()
    assert residual.shape == (len(train), len(genes)) and np.isfinite(residual).all()
    assert len(audit) == len(train)
    assert all(
        row["donor"] not in row["fit_donors"] and len(row["fit_donors"]) == 2 for row in audit
    )
    with pytest.raises(ValueError, match="disjoint"):
        fit.predict(Design("rna"), train, (8.0, 1.0, 0.0, 2))


def test_coordinate_windows_and_matched_controls(cohort):
    data, genome, cfg, rows = cohort
    train, test = next(fold_pairs(rows))
    genes = np.array([0, 1])
    fit = FeatureMap(data, genome, train, genes, cfg)
    tss, indices, distal = genome.locus("a", cfg, np.ones(len(data.ids["atac"]), dtype=bool))
    assert tss == 60 and set(indices).isdisjoint(distal) and len(indices) == 3
    shuffled = remap(train, train, data, "permutation", [2, 3])
    assert all(x.day == y.day and x.donor != y.donor for x, y in zip(train, shuffled, strict=True))
    assert remap(train, train, data, "permutation", [2, 3]) == shuffled
    assert remap(train, train, data, "permutation", [2, 3], 1) != shuffled
    assert remap(test, train, data, "substitution", [2, 3], 0) != remap(
        test, train, data, "substitution", [2, 3], 1
    )
    assert all(
        x.day <= y.day for y, x in zip(test, remap(test, train, data, "shift", [2, 3]), strict=True)
    )
    for obs, random in zip(fit.links, fit.random[503], strict=True):
        assert len(obs[2]) == len(random[2]) and len(obs[3]) == len(random[3])
        assert set(np.r_[obs[2], obs[3]]).isdisjoint(np.r_[random[2], random[3]])
    obs = fit.transform(test)
    for rep in ("global", "promoter", "cis"):
        first = Design(rep, rep, residual=True)
        control = Design(rep, rep, "rna_capacity", residual=True)
        assert candidates(first, cfg) == candidates(control, cfg)
        assert obs[rep].shape == obs["rna1" if rep == "promoter" else "rna2"].shape


def test_multi_output_targets_are_aligned():
    train = [Transition(d, 2, 3) for d in "abc"]
    test = [Transition("d", 2, 3)]
    x = np.array([[[-1.0], [1.0]], [[0.0], [0.0]], [[1.0], [-1.0]]])
    y = np.column_stack([x[:, 0, 0] * 2 + 3, x[:, 1, 0] * 3 - 5])
    predicted, coef = grouped_fit(x, y, train, np.array([[[2.0], [-2.0]]]), test, np.array([1e-9]))
    np.testing.assert_allclose(predicted, [[7.0, -11.0]], atol=1e-7)
    assert coef.shape == (2, 1)


def test_r2_preserves_negative_and_unavailable():
    from cisreg.temporal_forecasting.report import r_squared

    assert r_squared([0, 1], [0, 1]) == 1
    assert r_squared([0, 1], [1, 0]) == -3
    assert np.isnan(r_squared([3, 3], [1, 2]))
    assert np.isnan(r_squared([3], [1]))


def test_other_targets_do_not_change_a_crossfit_rna_context(cohort):
    data, genome, cfg, rows = cohort
    train, held = next(fold_pairs(rows))
    one = FeatureMap(data, genome, train, np.array([2]), cfg, compute_atac=False)
    two = FeatureMap(data, genome, train, np.array([2, 3]), cfg, compute_atac=False)
    assert "c" not in data.ids["rna"][one.rna_target_fits[2][0]]
    for key in ("current", "rna", "rna1", "rna2"):
        np.testing.assert_array_equal(
            one.transform(held)[key][:, 0], two.transform(held)[key][:, 0]
        )

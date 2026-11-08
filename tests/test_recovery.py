"""Recovery-specific safeguards for population roots, disconnected cells and honest gates."""

import numpy as np
import pandas as pd

from cisreg.analysis.recovery import (
    component_summary,
    evaluate_candidate,
    population_marker_evidence,
    population_roots,
)
from cisreg.phase2a_recovery import protected_snapshot


def test_population_roots_use_annotations_geometry_not_individual_zero_markers():
    scores = np.column_stack([np.linspace(0, 1, 60), np.zeros(60)])
    populations = np.array(["TAC-1"] * 40 + ["Hair Shaft-cuticle.cortex"] * 20)
    ids = np.array([f"c{i:03}" for i in range(60)])
    a = population_roots(scores, populations, ids, "TAC-1")
    b = population_roots(scores, populations, ids, "TAC-1")
    assert a == b
    assert len(set(r["cell_id"] for r in a)) == 3
    assert all(populations[r["row"]] == "TAC-1" for r in a)
    assert a[0]["kind"] == "medoid"
    # Expression is deliberately absent from this API: a zero in a root cell cannot veto it.
    centroid_distance = np.linalg.norm(scores[:40] - scores[:40].mean(axis=0), axis=1)
    for root in a[1:]:
        assert centroid_distance[root["row"]] <= np.median(centroid_distance)


def test_marker_availability_is_distinct_from_real_zero():
    from scipy import sparse

    expression = sparse.csr_matrix([[0.0, 2.0], [0.0, 3.0], [0.0, 0.0]])
    table, matrix = population_marker_evidence(
        expression,
        ["measured_off", "measured_on"],
        ["TAC-1", "TAC-1", "hair"],
        {"panel": ["measured_off", "measured_on", "absent"]},
    )
    assert "absent" not in matrix
    absent = table[table.gene.eq("absent")]
    assert not absent.measured.any() and absent.detection_rate.isna().all()
    off = table[table.gene.eq("measured_off")]
    assert off.measured.all() and off.detection_rate.eq(0).all()
    assert (
        table[(table.population.eq("TAC-1")) & table.gene.eq("measured_on")].detection_rate.iloc[0]
        == 1
    )


def test_component_summary_preserves_every_population_and_component():
    from scipy import sparse

    graph = sparse.block_diag([np.ones((3, 3)), np.ones((2, 2))], format="csr")
    table, components = component_summary(
        graph, np.array(["TAC-1", "TAC-1", "hair", "hair", "hair"]), root=0
    )
    assert table.n_cells.sum() == 5
    assert table.component.nunique() == 2
    assert table.loc[table.root_component, "n_cells"].sum() == 3
    assert components[0] != components[-1]


def test_candidate_thresholds_are_not_optimized_or_relaxed():
    rng = np.random.default_rng(5)
    n = 120
    scores = np.column_stack([np.linspace(0, 1, n), rng.normal(0, 0.01, n)]).astype(np.float32)
    populations = np.array(["TAC-1"] * 60 + ["Hair Shaft-cuticle.cortex"] * 60)
    markers = pd.DataFrame(
        {
            "Mki67": np.linspace(1, 0, n),
            "Top2a": np.linspace(1, 0, n),
            "Krt31": np.linspace(0, 1, n),
            "Wnt3": np.linspace(0, 1, n),
        }
    )
    config = {
        "seed": 42,
        "primary_neighbors": 30,
        "neighbors": [15, 30, 50],
        "gate": {
            "minimum_population_cells": 10,
            "minimum_root_component_fraction": 0.9,
            "minimum_population_separation": 1.01,
            "minimum_median_stability": 0.8,
            "minimum_stability": 0.6,
            "minimum_module_rho": 0.5,
            "minimum_marker_rho": 0.3,
        },
    }
    panels = {"terminal": ["Krt31", "Wnt3"], "cycling": ["Mki67", "Top2a"]}
    summary, comparisons, components, _, _ = evaluate_candidate(
        scores,
        populations,
        np.array([f"c{i}" for i in range(n)]),
        "TAC-1",
        "Hair Shaft-cuticle.cortex",
        markers,
        panels,
        config,
    )
    assert not summary["passed"]
    assert not summary["checks"]["endpoint_separation"]
    assert len(comparisons) == 9 and comparisons.is_primary.sum() == 1
    assert (~comparisons.is_primary).sum() == 8
    assert set(comparisons.neighbors) == {15, 30, 50}
    assert components.n_cells.sum() == n * 3
    assert config["gate"]["minimum_population_separation"] == 1.01


def test_protected_snapshot_ignores_recovery_and_detects_original_changes(tmp_path):
    from cisreg.phase1 import artifacts, artifacts_valid, write_json

    original = tmp_path / "data/interim/mouse_skin/phase2"
    original.mkdir(parents=True)
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"raw bytes")
    write_json(original / "phase1_preservation.json", artifacts(tmp_path, [raw]))
    experiment = original / "experiment.json"
    experiment.write_text('{"result": "original"}')
    before = protected_snapshot(tmp_path)
    recovery = tmp_path / "data/interim/mouse_skin/phase2a_recovery"
    recovery.mkdir()
    (recovery / "new.json").write_text('{"recovery": true}')
    assert protected_snapshot(tmp_path) == before
    assert artifacts_valid(tmp_path, before)
    experiment.write_text('{"result": "changed"}')
    assert not artifacts_valid(tmp_path, before)

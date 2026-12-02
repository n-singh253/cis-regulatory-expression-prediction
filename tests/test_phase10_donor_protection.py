import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cisreg.data.phase10_inputs import HumanMeasurements, sha
from cisreg.features.phase10_human import block_permutations


def test_external_access_requires_frozen_training_and_enforces_donors(tmp_path):
    reader = HumanMeasurements.__new__(HumanMeasurements)
    reader.work = tmp_path
    reader.meta = pd.DataFrame(
        {
            "DonorNumber": ["d1", "d2", "d3", "d1"],
            "cell_type": ["erythroid", "erythroid", "erythroid", "other"],
        },
        index=["a", "b", "c", "off_lineage"],
    )
    split = {
        "donors": {"train": ["d1"], "validation": ["d2"], "test": ["d3"]},
        "cohort": ["erythroid"],
    }
    (tmp_path / "split.json").write_text(json.dumps(split))
    reader.authorize("train", ["a"])
    reader.authorize("train", ["off_lineage"], cohort=False)
    for partition, cells in [
        ("train", ["a", "b"]),
        ("train", ["c"]),
        ("test", ["c"]),
        ("train", ["off_lineage"]),
        ("train", ["a", "a"]),
    ]:
        with pytest.raises(PermissionError):
            reader.authorize(partition, cells)
    with pytest.raises(FileNotFoundError):
        reader.authorize("validation", ["b"])
    checkpoint_manifest = tmp_path / "model_registry.csv"
    checkpoint_manifest.write_text("original manifest")
    (tmp_path / "training_complete.json").write_text(
        json.dumps({"model_registry.csv": sha(checkpoint_manifest)})
    )
    reader.authorize("validation", ["b"])
    with pytest.raises(PermissionError):
        reader.authorize("validation", ["b", "c"])
    checkpoint_manifest.write_text("changed manifest")
    with pytest.raises(PermissionError):
        reader.authorize("validation", ["b"])


def test_permutations_are_bijective_within_donor_and_rna_state():
    meta = pd.DataFrame({"DonorNumber": np.repeat(["d1", "d2"], 5)}, index=list("abcdefghij"))
    states = np.tile([0, 0, 1, 1, 2], 2)
    model = SimpleNamespace(predict=lambda pcs: pcs[:, 0].astype(int))
    mapping, ledger = block_permutations(
        states[:, None], meta, model, {"permutation_seeds": [503, 521]}
    )
    assert len(ledger) == 2
    for indices in mapping.values():
        np.testing.assert_array_equal(np.sort(indices), np.arange(10))
        np.testing.assert_array_equal(meta.DonorNumber.iloc[indices], meta.DonorNumber)
        np.testing.assert_array_equal(states[indices], states)
        np.testing.assert_array_equal(indices[[4, 9]], [4, 9])
        assert np.count_nonzero(indices != np.arange(10)) == 8

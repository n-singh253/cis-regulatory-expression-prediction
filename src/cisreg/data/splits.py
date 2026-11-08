"""Reproducible partitions using metadata only, never expression outcomes."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

CANDIDATE_POPULATIONS = (
    "TAC-1",
    "TAC-2",
    "Hair Shaft-cuticle.cortex",
    "IRS",
    "Medulla",
)


def validate_partitions(frame, group_key=None):
    """Require unique identifiers, three populated splits, and complete population overlap."""
    if not frame.index.is_unique:
        raise ValueError("Duplicate cell identifiers")
    active = frame[frame.partition.isin(["train", "validation", "test"])]
    if set(active.partition.unique()) != {"train", "validation", "test"}:
        raise ValueError("All three partitions must contain cells")
    expected = set(active.cell_type)
    for _, rows in active.groupby("partition"):
        if set(rows.cell_type) != expected:
            raise ValueError("Population coverage is missing from a partition")
    if group_key:
        if active[group_key].isna().any():
            raise ValueError("Missing biological group identifiers")
        if (active.groupby(group_key).partition.nunique() != 1).any():
            raise ValueError("Biological groups cross partitions")
    return True


def make_partitions(obs, *, seed=42, populations=CANDIDATE_POPULATIONS, group_key=None):
    """Freeze 70/15/15 metadata-stratified splits; group mode requires verified group IDs."""
    if not obs.index.is_unique or "cell_type" not in obs:
        raise ValueError("Unique cell IDs and cell_type metadata are required")
    frame = obs.sort_index().copy()
    # CSV round-trips nullable string indices as object indices; canonicalize the
    # in-memory dtype while preserving every identifier byte and its ordering.
    frame.index = pd.Index(frame.index.to_numpy(dtype=str), name="cell_id")
    if "split" in frame:
        frame = frame.rename(columns={"split": "inherited_split"})
    frame["partition"] = "excluded"
    candidates = frame.loc[frame.cell_type.isin(populations)]
    if set(candidates.cell_type) != set(populations):
        raise ValueError("Missing candidate population")
    ids = np.arange(len(candidates))
    if group_key is None:
        train, hold = train_test_split(
            ids, test_size=0.30, stratify=candidates.cell_type, random_state=seed
        )
        validation, test = train_test_split(
            hold, test_size=0.50, stratify=candidates.cell_type.iloc[hold], random_state=seed
        )
    else:
        if group_key not in candidates or candidates[group_key].isna().any():
            raise ValueError("Missing verified biological group identifiers")
        labels, groups = candidates.cell_type, candidates[group_key]
        best = None
        for offset in range(100):
            outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + offset)
            train, hold = next(outer.split(ids, groups=groups))
            inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + offset)
            try:
                a, b = next(inner.split(hold, groups=groups.iloc[hold]))
            except ValueError:
                continue
            validation, test = hold[a], hold[b]
            splits = [train, validation, test]
            if any(set(labels.iloc[v]) != set(labels) for v in splits):
                continue
            score = sum(
                abs(len(v) / len(ids) - f) for v, f in zip(splits, [0.7, 0.15, 0.15], strict=True)
            )
            if best is None or score < best[0]:
                best = score, splits
        if best is None:
            raise ValueError("No group-disjoint split with complete population coverage exists")
        train, validation, test = best[1]
    for name, positions in [("train", train), ("validation", validation), ("test", test)]:
        frame.loc[candidates.index[positions], "partition"] = name
    validate_partitions(frame, group_key=group_key)
    frame.index.name = "cell_id"
    return frame

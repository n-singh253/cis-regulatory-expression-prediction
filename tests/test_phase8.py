"""Structured initialization, masking, regularization and controls."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from cisreg.data.phase8_inputs import input_block, registry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return yaml.safe_load((ROOT / "configs/phase8.yaml").read_text())


def test_rna_initialization_and_zero_correction_heads(config):
    torch = pytest.importorskip("torch")
    from cisreg.models.phase6_mlp import network
    from cisreg.models.phase8_structured import StructuredNetwork, parameter_counts

    torch.manual_seed(17)
    expected = network(30, [64, 32], 0.1, "relu").eval()
    source = torch.randn(9, 32)
    torch.manual_seed(17)
    model = StructuredNetwork(1, 1, True, config, 0.1).eval()
    result = model(source)
    assert torch.equal(result.predict(), expected(source[:, :30]).ravel())
    assert torch.count_nonzero(result.promoter) == torch.count_nonzero(result.distal) == 0
    assert torch.all(result.gate_p == 0.5) and torch.all(result.gate_d == 0.5)
    assert parameter_counts(model)["n_parameters"] == 4201


def test_correction_and_gate_train_and_can_be_masked_independently(config):
    torch = pytest.importorskip("torch")
    from cisreg.models.phase8_structured import StructuredNetwork

    torch.manual_seed(73)
    model = StructuredNetwork(1, 1, True, config, 0.1).eval()
    x = torch.randn(11, 32)
    target = torch.full((11,), 2.0)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    for i in range(2):
        optim.zero_grad(set_to_none=True)
        parts = model(x)
        ((parts.predict() - target).square().mean() + model.penalty(parts, 0.1, 0.01)).backward()
        assert torch.count_nonzero(model.promoter[-1].weight.grad)
        assert torch.count_nonzero(model.distal[-1].weight.grad)
        if i > 0:
            assert torch.count_nonzero(model.gate.weight.grad)
        optim.step()
    parts = model(x)
    assert torch.equal(parts.predict(promoter=False, distal=False), parts.rna)
    torch.testing.assert_close(
        parts.predict(promoter=False), parts.rna + parts.gate_d * parts.distal
    )
    torch.testing.assert_close(
        parts.predict(distal=False), parts.rna + parts.gate_p * parts.promoter
    )
    altered = x.clone()
    altered[:, 30:] *= 50
    assert torch.equal(model(altered).rna, parts.rna)
    assert torch.equal(model(altered).gate_p, parts.gate_p)
    assert torch.all((parts.gate_d > 0) & (parts.gate_d < 1))


def test_controls_are_dimension_matched_and_permuted_jointly():
    config = {"controls": {"permutation_seeds": [503], "random_peak_seeds": [401]}}
    names = registry(config)
    rna = np.ones((3, 30))
    p = np.array([[3], [4], [5]])
    d = np.array([[6], [7], [8]])
    depth = np.arange(12).reshape(3, 4)
    ids = np.asarray(["c", "b", "a"])
    positions = np.asarray([2, 0, 1])
    visible = {
        "RNA": rna,
        "P": np.column_stack([rna, p]),
        "D-aggregate": np.column_stack([rna, d]),
        "RNA-depth": np.column_stack([rna, depth]),
        "D-aggregate-permuted-503": np.column_stack([rna, d[positions]]),
        "D-aggregate-random-401": np.column_stack([rna, d + 20]),
    }
    controls = {503: (ids, positions)}
    np.testing.assert_array_equal(
        input_block(names["S4"], visible, controls, ids)[:, 30:], np.column_stack([p, d])
    )
    np.testing.assert_array_equal(
        input_block(names["S4-depth"], visible, controls, ids)[:, 30:], depth[:, [2, 0]]
    )
    block = input_block(names["S4-permuted-503"], visible, controls, ids)
    np.testing.assert_array_equal(block[:, 30:], np.column_stack([p, d])[positions])
    block = input_block(names["S4-random-401"], visible, controls, ids)
    np.testing.assert_array_equal(block[:, 30:], np.column_stack([p, d + 20]))
    with pytest.raises(AssertionError):
        input_block(names["S4-permuted-503"], visible, controls, ids[::-1])


def test_closed_loop_checkpoint_replay_and_fold_only_scaling(config):
    pytest.importorskip("torch")
    from cisreg.models.phase6_mlp import fold_data
    from cisreg.models.phase8_structured import fit_model, replay

    rand = np.random.default_rng(14)
    x = rand.normal(size=(18, 32))
    y = rand.normal(size=18)
    query = rand.normal(size=(5, 32)) + 30
    fold = fold_data(x, y, query, y[:5])
    np.testing.assert_allclose(fold[-1].mean_, x.mean(axis=0))
    config["training"] = config["training"] | {"max_epochs": 3, "patience": 2, "batch_size": 6}
    candidate = config["candidates"][0]
    fit, history, _ = fit_model(fold, (1, 1), True, candidate, 42, config)
    assert fit["status"] == "completed"
    assert fit["best_epoch"] == min(history, key=lambda entry: entry[-1])[0]
    _, _, state = fit_model(fold_data(x, y), (1, 1), True, candidate, 42, config, epochs=2)
    _, _, repeated = fit_model(fold_data(x, y), (1, 1), True, candidate, 42, config, epochs=2)
    for key in state:
        np.testing.assert_array_equal(state[key], repeated[key])
    result = replay(state, query, {"promoter": True, "gated": True}, candidate, config)
    assert all(np.isfinite(v).all() and len(v) == 5 for v in result.values())

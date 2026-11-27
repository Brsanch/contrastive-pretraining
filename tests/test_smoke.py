"""Smoke and regression tests for contrastive-pretraining."""

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def test_standalone_imports():
    import configs
    import train_model
    import train_contrastive
    import train_geometric

    assert "7M" in configs.SCALE_CONFIGS
    assert callable(train_model.train)
    assert callable(train_contrastive.train_contrastive)
    assert callable(train_geometric.train_geometric)


def test_mps_training_rejected():
    import train_model
    import train_contrastive
    import train_geometric

    with pytest.raises(RuntimeError, match="HS-17"):
        train_model.train(size="7M", device_str="mps")

    with pytest.raises(RuntimeError, match="HS-17"):
        train_contrastive.train_contrastive(size="7M", device_str="mps")

    with pytest.raises(RuntimeError, match="HS-17"):
        train_geometric.train_geometric(size="7M", device_str="mps")

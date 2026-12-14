"""pytest 公共夹具：项目路径、配置、仿真世界与基础标定方案。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import build_world, load_config  # noqa: E402
from src.calibration_design import uniform_scheme  # noqa: E402


@pytest.fixture(scope="session")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def world(config):
    return build_world(config)


@pytest.fixture(scope="session")
def standard_scheme(world):
    budget = int(world.config["calibration"]["default_budget"])
    scheme = uniform_scheme(
        world.pool, budget, world.constraints, name=f"test_uniform_n{budget}"
    )
    assert scheme.valid
    return scheme


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)

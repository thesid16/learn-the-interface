from __future__ import annotations

import pytest

from ecc_gen.spec import ParamSpace


@pytest.fixture(scope="session")
def space() -> ParamSpace:
    """The loaded parameter space (configs/param_space.yaml), shared across the session."""
    return ParamSpace.load()

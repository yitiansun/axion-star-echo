from pathlib import Path

import numpy as np
import pytest


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def regression():
    """Compare arrays against a stored fixture; write it (and skip) if missing."""
    def check(name, rtol=1e-6, **arrays):
        fn = FIXTURE_DIR / f"{name}.npz"
        if not fn.exists():
            FIXTURE_DIR.mkdir(exist_ok=True)
            np.savez(fn, **arrays)
            pytest.skip(f"wrote fixture {fn.name}")
        ref = np.load(fn)
        assert set(ref.files) == set(arrays)
        for k, v in arrays.items():
            np.testing.assert_allclose(v, ref[k], rtol=rtol, equal_nan=True, err_msg=k)
    return check

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse.linalg

from irlba import svds


def numpy_svd(m: np.ndarray, n: int) -> object:
    # numpy has no truncated SVD, so compute the full thin one and slice
    u, d, vt = np.linalg.svd(m, full_matrices=False)
    return u[:, :n], d[:n], vt[:n].T


def scipy_svds(m: np.ndarray, n: int) -> object:
    return scipy.sparse.linalg.svds(m, n)


# CI deselects the numpy/scipy baselines (see codspeed.yml)
@pytest.mark.parametrize(
    "impl", [svds, numpy_svd, scipy_svds], ids=["irlba", "numpy", "scipy"]
)
@pytest.mark.parametrize(("shape", "n"), [((1000, 200), 10), ((2000, 300), 20)])
def test_svd_bench(
    benchmark, impl: Callable[[np.ndarray, int], object], shape: tuple[int, int], n: int
) -> None:
    m = np.random.default_rng(0).normal(size=shape)
    benchmark(impl, m, n)

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
import scipy.sparse.linalg

from irlba import pca, svds


def numpy_svd(m: np.ndarray, n: int) -> object:
    # numpy has no truncated SVD, so compute the full thin one and slice
    u, d, vt = np.linalg.svd(m, full_matrices=False)
    return u[:, :n], d[:n], vt[:n].T


def scipy_svds(m: np.ndarray, n: int) -> object:
    return scipy.sparse.linalg.svds(m, n)


# CI deselects the numpy/scipy baselines (see codspeed.yml)
# pca also exercises the centering/scaling wrappers and column statistics
@pytest.mark.parametrize(
    "impl",
    [svds, numpy_svd, scipy_svds, pca, partial(pca, scale=True)],
    ids=["svds", "numpy-svd", "scipy-svds", "pca", "pca-scaled"],
)
@pytest.mark.parametrize(("shape", "n"), [((1000, 200), 10), ((2000, 300), 20)])
@pytest.mark.parametrize("fmt", ["dense", "csr", "csc"])
def test_bench(
    benchmark,
    impl: Callable[[np.ndarray, int], object],
    shape: tuple[int, int],
    n: int,
    fmt: str,
) -> None:
    rng = np.random.default_rng(0)
    if fmt == "dense":
        m = rng.normal(size=shape)
    elif impl is numpy_svd:
        pytest.skip("numpy has no sparse SVD")
    else:
        # scale up to store as many values as the dense case
        density = 0.1
        shape = tuple(round(s / density**0.5) for s in shape)
        m = scipy.sparse.random_array(shape, density=density, format=fmt, rng=rng)
    benchmark(impl, m, n)

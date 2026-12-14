from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pytest
import scipy.sparse
import sparse

from irlba import Options, pca, svds

if TYPE_CHECKING:
    from irlba import Input  # only exists in the stub


def scipy_duplicates(m: np.ndarray) -> scipy.sparse.csr_array:
    """Make a CSR array with every value split into two duplicate entries."""
    csr = scipy.sparse.csr_array(m)
    buffers = np.repeat(csr.data / 2, 2), np.repeat(csr.indices, 2), csr.indptr * 2
    dup = scipy.sparse.csr_array(buffers, shape=m.shape)
    assert not dup.has_canonical_format
    return dup


TO_MAT: dict[str, Callable[[np.ndarray], Input]] = {
    "C": np.ascontiguousarray,
    "F": np.asfortranarray,
    "scipy-csr": scipy.sparse.csr_array,
    "scipy-csc": scipy.sparse.csc_matrix,
    "scipy-coo": scipy.sparse.coo_array,
    "scipy-bsr": scipy.sparse.bsr_array,
    "scipy-duplicates": scipy_duplicates,
    "pydata-csr": lambda m: sparse.GCXS.from_numpy(m, compressed_axes=(0,)),
    "pydata-csc": lambda m: sparse.GCXS.from_numpy(m, compressed_axes=(1,)),
    "pydata-coo": sparse.COO.from_numpy,
}


@pytest.fixture(params=TO_MAT)
def to_mat(request: pytest.FixtureRequest) -> Callable[[np.ndarray], Input]:
    return TO_MAT[request.param]


@pytest.fixture
def m() -> np.ndarray:
    rng = np.random.default_rng()
    m = rng.normal(size=(50, 30))
    m[rng.random(m.shape) < 0.7] = 0  # sparse enough to have implicit zeros
    return m


def test_irlba(m: np.ndarray, to_mat: Callable[[np.ndarray], Input]) -> None:
    mat = to_mat(m)
    u, d, v, converged, _ = svds(mat, 3)
    assert converged
    np.testing.assert_allclose(d, np.linalg.svd(m, compute_uv=False)[:3])
    assert u.shape == (50, 3)
    assert v.shape == (30, 3)

    out = np.empty((50, 3)), np.empty(3), np.empty((30, 3))
    res = svds(mat, 3, out_u=out[0], out_d=out[1], out_v=out[2])
    assert all(r is o for r, o in zip(res, out))
    np.testing.assert_allclose(res[1], d)

    with pytest.raises(ValueError, match=r"out_d has shape \[4\]"):
        svds(mat, 3, out_d=np.empty(4))

    with pytest.raises(ValueError, match=r"cannot be greater than"):
        svds(mat, 40)
    _, d_all, *_ = svds(mat, 40, options=Options(cap_number=True))
    np.testing.assert_allclose(d_all, np.linalg.svd(m, compute_uv=False))


@pytest.mark.parametrize("scale", [False, True])
def test_pca(
    m: np.ndarray, to_mat: Callable[[np.ndarray], Input], *, scale: bool
) -> None:
    scores, rotation, variances, converged, _ = pca(to_mat(m), 3, scale=scale)
    assert converged
    c = m - m.mean(axis=0)
    if scale:
        c /= c.std(axis=0, ddof=1)
    d = np.linalg.svd(c, compute_uv=False)[:3]
    np.testing.assert_allclose(variances, d**2 / (len(m) - 1))
    assert scores.shape == (50, 3)
    assert rotation.shape == (30, 3)
    np.testing.assert_allclose(np.abs(scores), np.abs(c @ rotation))

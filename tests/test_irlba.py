import numpy as np
import pytest

from irlba import pca, svds


@pytest.mark.parametrize("order", ["C", "F"])
def test_irlba(order: str) -> None:
    m = np.random.default_rng(0).normal(size=(50, 30))
    m = np.asarray(m, order=order)
    u, d, v, converged, _ = svds(m, 3)
    assert converged
    np.testing.assert_allclose(d, np.linalg.svd(m, compute_uv=False)[:3])
    assert u.shape == (50, 3)
    assert v.shape == (30, 3)

    out = np.empty((50, 3)), np.empty(3), np.empty((30, 3))
    res = svds(m, 3, *out)
    assert all(r is o for r, o in zip(res, out))
    np.testing.assert_allclose(res[1], d)

    with pytest.raises(ValueError, match=r"out_d has shape \[4\]"):
        svds(m, 3, out_d=np.empty(4))


@pytest.mark.parametrize("scale", [False, True])
def test_pca(*, scale: bool) -> None:
    m = np.random.default_rng(0).normal(size=(50, 30))
    scores, rotation, variances, converged, _ = pca(m, 3, scale=scale)
    assert converged
    c = m - m.mean(axis=0)
    if scale:
        c /= c.std(axis=0, ddof=1)
    d = np.linalg.svd(c, compute_uv=False)[:3]
    np.testing.assert_allclose(variances, d**2 / (len(m) - 1))
    assert scores.shape == (50, 3)
    assert rotation.shape == (30, 3)
    np.testing.assert_allclose(np.abs(scores), np.abs(c @ rotation))

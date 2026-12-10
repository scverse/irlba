# irlba

Fast truncated SVD and PCA for dense and sparse matrices, using the implicitly restarted Lanczos bidiagonalization algorithm (IRLBA).
Written in Rust with Python bindings.

## Usage

```python
import scipy.sparse
from irlba import pca, svds

mat = scipy.sparse.random_array((10_000, 2_000), density=0.1, format="csr")

u, d, v, converged, restarts = svds(mat, 10)
scores, rotation, variances, converged, restarts = pca(mat, 10, scale=True)
```

Both functions accept 2D `float64` NumPy arrays, any `scipy.sparse` matrix or array, and `sparse.COO` / `sparse.GCXS` arrays from [pydata sparse](https://sparse.pydata.org/).
CSR and CSC input is used without copying; other sparse formats are converted to CSR first.
`pca` centers (and optionally scales) the columns without making the matrix dense.

## Benchmarks

Best time per call, on an Apple Silicon Mac with a release build.
Sparse matrices have 10% density.
Times are the best of many runs.
Individual runs of irlba on sparse input vary by up to 30% (scipy’s by under 10%), probably because of multithreading (TODO).

| Matrix                  |    svds |     pca | pca (scaled) | scipy `svds` | numpy `svd` |
| ----------------------- | ------: | ------: | -----------: | -----------: | ----------: |
| dense 1000×200, n=10    | 0.86 ms | 0.90 ms |      0.89 ms |       1.3 ms |      2.6 ms |
| dense 2000×300, n=20    | 15.0 ms | 15.3 ms |      15.5 ms |      13.1 ms |     15.6 ms |
| CSR 3162×632, n=10      | 12.1 ms | 13.8 ms |      13.0 ms |      60.6 ms |           – |
| CSR 6325×949, n=20      |   88 ms |   95 ms |       100 ms |       216 ms |           – |
| CSC 3162×632, n=10      | 12.0 ms | 13.0 ms |      13.1 ms |      76.2 ms |           – |
| CSC 6325×949, n=20      |   94 ms |  106 ms |       117 ms |       283 ms |           – |

numpy has no truncated SVD, so its column is the full thin SVD.
To reproduce, run `just bench` (see [tests/test_bench.py](tests/test_bench.py)).

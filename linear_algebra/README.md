# linear_algebra — Mathematics for Machine Learning (Coursera)

My solutions to the programming assignments from the Imperial College London
[Mathematics for Machine Learning: Linear Algebra](https://www.coursera.org/learn/linear-algebra-machine-learning)
course on Coursera, rewritten as small, tested, importable Python modules.

## What's inside

| # | Module | Concept | Key function(s) |
|---|--------|---------|-----------------|
| 1 | [`special_matrices.py`](mml_linalg/special_matrices.py) | Gaussian elimination, echelon form, singular matrices | `is_singular` |
| 2 | [`gram_schmidt.py`](mml_linalg/gram_schmidt.py) | Orthonormal bases, linear independence, span dimension | `gs_basis`, `dimension` |
| 3 | [`reflection.py`](mml_linalg/reflection.py) | Change of basis: `T = E T_E E⁻¹` | `build_reflection_matrix` |
| 4 | [`pagerank.py`](mml_linalg/pagerank.py) | Eigenvectors, power iteration, damping | `page_rank` |

The modules build on each other: `reflection` uses `gs_basis` from `gram_schmidt`.

## Quick start

```bash
git clone <this-repo>
cd cs-toolbox/linear_algebra
pip install -r requirements.txt

python -m mml_linalg.gram_schmidt     # run any module's demo
python -m pytest                      # run the test suite
```

```python
import numpy as np
from mml_linalg.pagerank import page_rank, random_link_matrix

L = random_link_matrix(100, seed=0)
ranks = page_rank(L, d=0.85)
print(ranks.argsort()[::-1][:5])      # top 5 pages
```

## Ideas in brief

1. **Singularity.** Row-reduce to echelon form. If a zero pivot can't be fixed by adding a lower row, no inverse exists.
2. **Gram-Schmidt.** Subtract each vector's projections onto the earlier ones, then normalise. A vector that collapses to zero was linearly dependent, so the number of non-zero columns is the dimension of the span.
3. **Reflection.** Reflecting is trivial in an orthonormal basis (`diag(1, -1)`). Convert into that basis with `E`, reflect, and convert back: `T = E T_E E⁻¹`.
4. **PageRank.** The ranking is the principal eigenvector of the damped link matrix `M = dL + (1-d)/n · J`, found by repeatedly applying `M`. The implementation never builds the dense `M`; it uses `M r = d·(L r) + (1-d)/n · Σr`.

## Notes on the conversion

The original Coursera notebooks depend on course-provided helper files, so they aren't included.
Changes made when turning them into modules: snake_case names, docstrings, `np.float_` → `np.float64`
(removed in NumPy 2.0), tolerance-based zero checks instead of `== 0`, and the repeated per-row functions
replaced by loops that work for any matrix size.

## Tests

`tests/` checks each module against the outputs from the original notebooks, against NumPy
(`np.linalg.det`, `np.linalg.eig`), and against mathematical properties (orthonormality, `T² = I`, ranks sum to 100).

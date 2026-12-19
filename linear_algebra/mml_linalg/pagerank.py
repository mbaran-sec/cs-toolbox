"""PageRank via the power-iteration method.

Model: a "random surfer" follows a link on the current page with probability
``d`` and jumps to a uniformly random page with probability ``1 - d``.

    M = d * L + (1 - d) / n * J        (J = n x n matrix of ones)

``L`` is the column-stochastic link matrix: ``L[i, j]`` is the probability of
going from page ``j`` to page ``i``. The PageRank vector ``r`` is the principal
eigenvector of ``M`` (eigenvalue 1), found by repeating ``r <- M r`` until it
stops changing.
"""

import numpy as np
import numpy.linalg as la


def page_rank(link_matrix, d=0.85, tol=1e-6, max_iter=1000):
    """Return the PageRank vector, scaled so the entries sum to 100.

    Parameters
    ----------
    link_matrix : (n, n) array_like
        Column-stochastic link matrix (each column sums to 1).
    d : float
        Damping parameter in (0, 1]. ``d = 1`` means no random jumps.
    tol : float
        Stop when successive iterates differ by less than this (2-norm).
    max_iter : int
        Safety cap on the number of iterations.
    """
    L = np.asarray(link_matrix, dtype=np.float64)
    n = L.shape[0]
    r = np.full(n, 100.0 / n)  # start with equal weight on every page

    for _ in range(max_iter):
        # M @ r, without ever building the dense n x n matrix M:
        # (d*L + (1-d)/n * J) @ r  ==  d * (L @ r) + (1-d)/n * sum(r)
        r_next = d * (L @ r) + (1 - d) / n * r.sum()
        converged = la.norm(r_next - r) < tol
        r = r_next
        if converged:
            break
    return r


def random_link_matrix(n, link_prob=0.1, seed=None):
    """Generate a random column-stochastic link matrix for ``n`` pages.

    Pages with no outgoing links ("dangling" pages) link to every page equally.
    """
    rng = np.random.default_rng(seed)
    links = (rng.random((n, n)) < link_prob).astype(np.float64)
    np.fill_diagonal(links, 0.0)  # no self-links
    dangling = links.sum(axis=0) == 0
    links[:, dangling] = 1.0
    return links / links.sum(axis=0)


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=3)

    # Micro-internet from the worksheet: Avocado, Bullseye, CatBabel, Dromeda, eTings, FaceSpace
    L = np.array([[0,   1/2, 1/3, 0, 0,   0  ],
                  [1/3, 0,   0,   0, 1/2, 0  ],
                  [1/3, 1/2, 0,   1, 0,   1/2],
                  [1/3, 0,   1/3, 0, 1/2, 1/2],
                  [0,   0,   0,   0, 0,   0  ],
                  [0,   0,   1/3, 0, 0,   0  ]])
    print("6-page internet:", page_rank(L, d=1.0, tol=1e-9))

    # Add Geoff's site (links only to itself) - it hoards all the traffic without damping...
    L2 = np.array([[0,   1/2, 1/3, 0, 0,   0,   0],
                   [1/3, 0,   0,   0, 1/2, 0,   0],
                   [1/3, 1/2, 0,   1, 0,   1/3, 0],
                   [1/3, 0,   1/3, 0, 1/2, 1/3, 0],
                   [0,   0,   0,   0, 0,   0,   0],
                   [0,   0,   1/3, 0, 0,   0,   0],
                   [0,   0,   0,   0, 0,   1/3, 1]])
    print("Geoff, d=1.0:   ", page_rank(L2, d=1.0, tol=1e-2))
    # ...and damping brings the ranking back to something sensible.
    print("Geoff, d=0.5:   ", page_rank(L2, d=0.5))

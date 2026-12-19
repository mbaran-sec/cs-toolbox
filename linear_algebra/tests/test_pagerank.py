import numpy as np

from mml_linalg.pagerank import page_rank, random_link_matrix

L = np.array([[0,   1/2, 1/3, 0, 0,   0  ],
              [1/3, 0,   0,   0, 1/2, 0  ],
              [1/3, 1/2, 0,   1, 0,   1/2],
              [1/3, 0,   1/3, 0, 1/2, 1/2],
              [0,   0,   0,   0, 0,   0  ],
              [0,   0,   1/3, 0, 0,   0  ]])


def principal_eigenvector(M):
    vals, vecs = np.linalg.eig(M)
    v = np.real(vecs[:, np.argmax(np.abs(vals))])
    return 100 * v / v.sum()


def test_worksheet_ranking_order():
    r = page_rank(L, d=1.0, tol=1e-12)
    names = "ABCDEF"
    order = "".join(names[i] for i in np.argsort(-r))
    # CatBabel, Dromeda, Avocado, FaceSpace, Bullseye, eTings
    assert order == "CDAFBE"


def test_matches_eig_without_damping():
    r = page_rank(L, d=1.0, tol=1e-12)
    np.testing.assert_allclose(r, principal_eigenvector(L), atol=1e-6)


def test_matches_eig_with_damping():
    Lr = random_link_matrix(50, seed=1)
    d = 0.85
    M = d * Lr + (1 - d) / 50 * np.ones((50, 50))
    np.testing.assert_allclose(page_rank(Lr, d=d, tol=1e-12), principal_eigenvector(M), atol=1e-6)


def test_ranks_sum_to_100():
    assert abs(page_rank(random_link_matrix(30, seed=2)).sum() - 100) < 1e-6


def test_random_link_matrix_is_column_stochastic():
    np.testing.assert_allclose(random_link_matrix(40, seed=3).sum(axis=0), 1.0)

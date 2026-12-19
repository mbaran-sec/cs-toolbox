import numpy as np

from mml_linalg.gram_schmidt import gs_basis, dimension

V = np.array([[1, 0, 2, 6], [0, 1, 8, 2], [2, 8, 3, 1], [1, -6, 2, 3]], dtype=float)


def test_matches_notebook_output():
    expected = np.array([[0.40824829, -0.1814885, 0.04982278, 0.89325973],
                         [0.0, 0.1088931, 0.99349591, -0.03328918],
                         [0.81649658, 0.50816781, -0.06462163, -0.26631346],
                         [0.40824829, -0.83484711, 0.07942048, -0.36063281]])
    np.testing.assert_allclose(gs_basis(V), expected, atol=1e-7)


def test_columns_are_orthonormal():
    E = gs_basis(V)
    np.testing.assert_allclose(E.T @ E, np.eye(4), atol=1e-12)


def test_idempotent():
    np.testing.assert_allclose(gs_basis(gs_basis(V)), gs_basis(V), atol=1e-12)


def test_non_square_and_dependent_columns():
    A = [[3, 2, 3], [2, 5, -1], [2, 4, 8], [12, 2, 1]]
    B = [[6, 2, 1, 7, 5], [2, 8, 5, -4, 1], [1, -6, 3, 2, 8]]
    C = [[1, 0, 2], [0, 1, -3], [1, 0, 2]]
    assert dimension(A) == 3
    assert dimension(B) == 3   # 5 vectors in 3D
    assert dimension(C) == 2   # third column is dependent
    assert not gs_basis(C)[:, 2].any()


def test_input_not_mutated():
    A = V.copy()
    gs_basis(A)
    np.testing.assert_array_equal(A, V)

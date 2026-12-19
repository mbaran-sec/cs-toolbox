import numpy as np
import pytest

from mml_linalg.special_matrices import is_singular, fix_row


def test_block_singular_matrix():
    A = [[2, 0, 0, 0], [0, 3, 0, 0], [0, 0, 4, 4], [0, 0, 5, 5]]
    assert is_singular(A) is True


def test_invertible_matrix_needing_row_swaps():
    # Top-left entry is 0, so rows must be added to create a pivot.
    A = [[0, 7, -5, 3], [2, 8, 0, 4], [3, 12, 0, 5], [1, 3, 1, 3]]
    assert is_singular(A) is False


def test_matches_numpy_on_random_matrices():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = rng.integers(-3, 4, size=(4, 4))
        assert is_singular(A) == (abs(np.linalg.det(A)) < 1e-9)


def test_does_not_mutate_input():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    before = A.copy()
    is_singular(A)
    np.testing.assert_array_equal(A, before)


def test_reproduces_notebook_row_reduction():
    A = np.array([[0, 7, -5, 3], [2, 8, 0, 4], [3, 12, 0, 5], [1, 3, 1, 3]], dtype=float)
    for i in range(4):
        fix_row(A, i)
    expected = np.array([[1, 7.5, -2.5, 3.5],
                         [0, 1, -0.71428571, 0.42857143],
                         [0, 0, 1, 1.5],
                         [0, 0, 0, 1]])
    np.testing.assert_allclose(A, expected, atol=1e-7)


def test_rejects_non_square():
    with pytest.raises(ValueError):
        is_singular(np.ones((2, 3)))

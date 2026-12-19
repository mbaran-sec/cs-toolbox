import numpy as np

from mml_linalg.reflection import build_reflection_matrix

BEAR = np.array([[1, -1], [1.5, 2]])


def test_involution_and_mirror_fixed():
    T = build_reflection_matrix(BEAR)
    np.testing.assert_allclose(T @ T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(T @ BEAR[:, 0], BEAR[:, 0], atol=1e-12)


def test_perpendicular_vector_is_negated():
    T = build_reflection_matrix(BEAR)
    m = BEAR[:, 0]
    perp = np.array([-m[1], m[0]])  # truly perpendicular to the mirror
    np.testing.assert_allclose(T @ perp, -perp, atol=1e-12)


def test_orthonormal_basis_axis_mirror():
    # Mirror along x-axis -> flips y.
    T = build_reflection_matrix(np.eye(2))
    np.testing.assert_allclose(T, np.diag([1, -1]), atol=1e-12)

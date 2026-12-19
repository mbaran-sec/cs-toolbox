"""Reflecting Bear: reflection in a mirror given in a non-orthonormal basis.

Bear's coordinates are skewed, so "perpendicular to the mirror" in his basis is
not truly perpendicular. The fix is a change of basis:

    1. Orthonormalise Bear's basis with Gram-Schmidt  ->  E
    2. In the orthonormal basis the mirror simply negates the last component:
       T_E = diag(1, ..., 1, -1)
    3. Convert back to Bear's coordinates:  T = E @ T_E @ E^{-1}
"""

import numpy as np

from .gram_schmidt import gs_basis


def build_reflection_matrix(basis):
    """Return the matrix ``T`` that reflects vectors in the mirror.

    Parameters
    ----------
    basis : (n, n) array_like
        Columns are the basis vectors. The mirror lies along the span of the
        first ``n - 1`` columns (for Bear, n = 2: the mirror is the first axis).
    """
    E = gs_basis(basis)  # orthonormal basis of the mirror's frame

    n = E.shape[0]
    T_E = np.eye(n)
    T_E[-1, -1] = -1.0  # reflection negates the component perpendicular to the mirror

    # E is orthonormal, so E^{-1} == E^T (cheaper and more stable than inv(E)).
    return E @ T_E @ E.T


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=4)

    bear_basis = np.array([[1, -1],
                           [1.5, 2]])
    T = build_reflection_matrix(bear_basis)
    print("Reflection matrix T:\n", T)

    mirror_dir = bear_basis[:, 0]
    print("T leaves the mirror direction unchanged:", np.allclose(T @ mirror_dir, mirror_dir))
    print("Reflecting twice gives the identity:    ", np.allclose(T @ T, np.eye(2)))

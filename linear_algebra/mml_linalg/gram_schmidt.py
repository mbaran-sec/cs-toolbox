"""The Gram-Schmidt process: build an orthonormal basis from a set of vectors.

The input vectors are the *columns* of a matrix ``A``. Each column is made
orthogonal to all the columns before it, then normalised to length 1. A column
that is a linear combination of earlier ones is left with nothing after the
subtraction, so it becomes the zero vector. That is what lets us count the
dimension of the space the vectors span.
"""

import numpy as np
import numpy.linalg as la

# Anything shorter than this after subtraction is treated as numerical noise,
# i.e. the vector was linearly dependent on the previous ones.
TOLERANCE = 1e-10


def gs_basis(A, tol=TOLERANCE):
    """Return a matrix whose columns are an orthonormal basis for the columns of ``A``.

    Linearly dependent columns come back as zero vectors.

    Examples
    --------
    >>> gs_basis([[1, 0, 2], [0, 1, -3], [1, 0, 2]])[:, 2]
    array([0., 0., 0.])
    """
    B = np.array(A, dtype=np.float64)  # copy, so the caller's matrix is untouched

    for i in range(B.shape[1]):
        # Remove the component of column i along every earlier (unit) column.
        for j in range(i):
            B[:, i] -= (B[:, i] @ B[:, j]) * B[:, j]

        # Normalise if anything is left, otherwise the column was dependent.
        norm = la.norm(B[:, i])
        if norm > tol:
            B[:, i] /= norm
        else:
            B[:, i] = 0.0

    return B


def dimension(A, tol=TOLERANCE):
    """Dimension of the space spanned by the columns of ``A``.

    After Gram-Schmidt every column has norm 1 (independent) or 0 (dependent),
    so the dimension is the number of non-zero columns.
    """
    return int(np.count_nonzero(la.norm(gs_basis(A, tol), axis=0)))


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=6)

    V = np.array([[1, 0, 2, 6],
                  [0, 1, 8, 2],
                  [2, 8, 3, 1],
                  [1, -6, 2, 3]])
    print("Orthonormal basis of V:\n", gs_basis(V))

    # Idempotent: orthonormalising an orthonormal set changes nothing.
    print("Idempotent:", np.allclose(gs_basis(gs_basis(V)), gs_basis(V)))

    # Non-square input: 3 vectors living in 4D.
    A = np.array([[3, 2, 3], [2, 5, -1], [2, 4, 8], [12, 2, 1]])
    print("dim span(A) =", dimension(A))  # 3

    # Third column = 2*first - 3*second, so only 2 dimensions are spanned.
    C = np.array([[1, 0, 2], [0, 1, -3], [1, 0, 2]])
    print("dim span(C) =", dimension(C))  # 2

"""Detecting singular matrices by reducing them to echelon form.

A square matrix has an inverse only if row reduction can put a 1 on every
diagonal position. If a diagonal entry is zero and no lower row can be added
to fix it, the matrix is singular (no inverse exists).

Algorithm, for each row ``i`` from top to bottom:
    1. Subtract multiples of the rows above to zero the sub-diagonal entries.
    2. If the diagonal entry ``A[i, i]`` is zero, add a lower row to row ``i``
       and repeat step 1. Try each lower row in turn.
    3. If it is still zero, the matrix is singular.
    4. Otherwise divide the row by ``A[i, i]`` so the diagonal entry becomes 1.
"""

import numpy as np

# Floating-point arithmetic rarely produces an exact 0.0, so compare against a
# small tolerance instead of using ``== 0``.
TOLERANCE = 1e-12


class MatrixIsSingular(Exception):
    """Raised when a leading 1 cannot be placed on the diagonal."""


def fix_row(A, i, tol=TOLERANCE):
    """Row-reduce row ``i`` of ``A`` in place (rows ``0..i-1`` must already be reduced).

    Raises
    ------
    MatrixIsSingular
        If row ``i`` cannot be given a non-zero diagonal entry.
    """
    n = A.shape[0]

    def clear_sub_diagonal():
        for j in range(i):
            A[i] = A[i] - A[i, j] * A[j]

    clear_sub_diagonal()

    # Diagonal entry is zero: borrow from the rows below, one at a time.
    for k in range(i + 1, n):
        if abs(A[i, i]) > tol:
            break
        A[i] = A[i] + A[k]
        clear_sub_diagonal()

    if abs(A[i, i]) <= tol:
        raise MatrixIsSingular(f"Cannot place a non-zero pivot in row {i}.")

    A[i] = A[i] / A[i, i]
    return A


def is_singular(A, tol=TOLERANCE):
    """Return ``True`` if the square matrix ``A`` is singular, else ``False``."""
    B = np.array(A, dtype=np.float64)  # work on a copy, never mutate the input
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("A must be a square matrix.")
    try:
        for i in range(B.shape[0]):
            fix_row(B, i, tol)
    except MatrixIsSingular:
        return True
    return False


if __name__ == "__main__":
    singular = np.array([[2, 0, 0, 0],
                         [0, 3, 0, 0],
                         [0, 0, 4, 4],
                         [0, 0, 5, 5]])
    invertible = np.array([[0, 7, -5, 3],
                           [2, 8, 0, 4],
                           [3, 12, 0, 5],
                           [1, 3, 1, 3]])
    print("singular matrix   ->", is_singular(singular))    # True
    print("invertible matrix ->", is_singular(invertible))  # False

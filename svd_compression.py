"""Handwritten SVD, rank-k compression, and reconstruction from singular triplets.

The factorization follows the course notes:
Householder bidiagonalization, tridiagonal QR on B^T B, then column-pivoted QR.
Library SVD is not used here.
"""

from __future__ import annotations

import numpy as np


def _sign(x: float) -> float:
    return 1.0 if x >= 0.0 else -1.0


def householder_vector(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Return v and beta such that H = I - beta v v^T maps x to -sign(x1)||x|| e1.

    If x is already aligned with e1 or is zero, beta = 0 and H is the identity.
    """
    x = np.asarray(x, dtype=float)
    norm_x = np.linalg.norm(x)
    if norm_x == 0.0:
        return np.zeros_like(x), 0.0

    v = x.copy()
    v[0] = v[0] + _sign(v[0]) * norm_x
    v_norm_sq = np.dot(v, v)
    if v_norm_sq == 0.0:
        return np.zeros_like(x), 0.0
    beta = 2.0 / v_norm_sq
    return v, beta


def apply_householder_left(B: np.ndarray, v: np.ndarray, beta: float, row0: int, col0: int) -> None:
    """Overwrite B[row0:, col0:] with H B[row0:, col0:], H = I - beta v v^T."""
    if beta == 0.0:
        return
    panel = B[row0:, col0:]
    panel -= beta * np.outer(v, v @ panel)


def apply_householder_right(B: np.ndarray, v: np.ndarray, beta: float, row0: int, col0: int) -> None:
    """Overwrite B[row0:, col0:] with B[row0:, col0:] H, H = I - beta v v^T."""
    if beta == 0.0:
        return
    panel = B[row0:, col0:]
    panel -= beta * np.outer(panel @ v, v)


def bidiagonalize(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Householder bidiagonalization of A with m >= n.

    Returns
    -------
    B : ndarray, shape (m, n)
        Upper bidiagonal matrix satisfying P A H = B for orthogonal P, H.
    H : ndarray, shape (n, n)
        Accumulated right Householder product.
    """
    B = np.array(A, dtype=float, copy=True)
    m, n = B.shape
    if m < n:
        raise ValueError("bidiagonalize expects m >= n; transpose the input otherwise")

    H = np.eye(n)

    for k in range(n):
        v, beta = householder_vector(B[k:, k])
        apply_householder_left(B, v, beta, k, k)
        B[k + 1 :, k] = 0.0

        if k < n - 2:
            v, beta = householder_vector(B[k, k + 1 :])
            apply_householder_right(B, v, beta, k, k + 1)
            apply_householder_right(H, v, beta, 0, k + 1)
            B[k, k + 2 :] = 0.0

    return B, H


def bidiagonal_gram(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal and off-diagonal of the symmetric tridiagonal matrix B^T B."""
    alpha = np.diag(B[: B.shape[1], :]).copy()
    beta = np.diag(B[: B.shape[1], :], k=1).copy()
    n = alpha.size
    diag = np.empty(n)
    off = np.empty(max(n - 1, 0))
    diag[0] = alpha[0] ** 2
    for i in range(1, n):
        diag[i] = beta[i - 1] ** 2 + alpha[i] ** 2
        off[i - 1] = alpha[i - 1] * beta[i - 1]
    return diag, off


def _wilkinson_shift(d_last: float, d_prev: float, e_last: float) -> float:
    delta = 0.5 * (d_prev - d_last)
    if delta == 0.0:
        sign_delta = 1.0
    else:
        sign_delta = _sign(delta)
    return d_last - (e_last ** 2) / (delta + sign_delta * np.hypot(delta, e_last))


def tridiagonal_qr_eigen(
    diag: np.ndarray,
    off: np.ndarray,
    tol: float = 1e-15,
    max_sweeps: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric tridiagonal QR algorithm with Wilkinson shifts.

    Returns eigenvalues and an orthogonal eigenvector matrix Q such that
    T ≈ Q diag(w) Q^T.
    """
    d = np.array(diag, dtype=float, copy=True)
    e = np.array(off, dtype=float, copy=True)
    n = d.size
    Q = np.eye(n)
    if n == 0:
        return d, Q
    if n == 1:
        return d, Q

    if max_sweeps is None:
        max_sweeps = 40 * n * n

    def negligible(i: int) -> bool:
        return abs(e[i]) <= tol * (abs(d[i]) + abs(d[i + 1]) + 1e-30)

    sweeps = 0
    m = n - 1
    while m > 0 and sweeps < max_sweeps:
        sweeps += 1
        while m > 0 and negligible(m - 1):
            e[m - 1] = 0.0
            m -= 1
        if m == 0:
            break

        l = m
        while l > 0 and not negligible(l - 1):
            l -= 1
        if l > 0:
            e[l - 1] = 0.0

        mu = _wilkinson_shift(d[m], d[m - 1], e[m - 1])

        # Implicit QR step on the unreduced block l..m.
        x = d[l] - mu
        z = e[l]
        for k in range(l, m):
            r = np.hypot(x, z)
            if r == 0.0:
                c, s = 1.0, 0.0
            else:
                c, s = x / r, z / r

            if k > l:
                e[k - 1] = r

            d_k = d[k]
            d_k1 = d[k + 1]
            e_k = e[k]
            d[k] = c * c * d_k + 2.0 * c * s * e_k + s * s * d_k1
            d[k + 1] = s * s * d_k - 2.0 * c * s * e_k + c * c * d_k1
            e[k] = c * s * (d_k1 - d_k) + (c * c - s * s) * e_k

            if k < m - 1:
                z = s * e[k + 1]
                e[k + 1] *= c

            x = e[k]
            Q[:, k], Q[:, k + 1] = (
                c * Q[:, k] + s * Q[:, k + 1],
                -s * Q[:, k] + c * Q[:, k + 1],
            )

    if m > 0:
        raise RuntimeError("tridiagonal QR did not converge")

    return d, Q


def column_pivoted_qr(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin Householder QR with column pivoting: C P = Q R.

    Q has shape (m, n), R is n x n upper triangular, P is the permutation matrix.
    """
    Q_factor_input = np.array(C, dtype=float, copy=True)
    m, n = Q_factor_input.shape
    col_norms_sq = np.sum(Q_factor_input ** 2, axis=0)
    perm = np.arange(n)
    reflectors: list[tuple[np.ndarray, float, int]] = []

    for k in range(n):
        pivot = k + int(np.argmax(col_norms_sq[k:]))
        if pivot != k:
            Q_factor_input[:, [k, pivot]] = Q_factor_input[:, [pivot, k]]
            col_norms_sq[k], col_norms_sq[pivot] = col_norms_sq[pivot], col_norms_sq[k]
            perm[k], perm[pivot] = perm[pivot], perm[k]

        v, beta = householder_vector(Q_factor_input[k:, k])
        apply_householder_left(Q_factor_input, v, beta, k, k)
        Q_factor_input[k + 1 :, k] = 0.0
        reflectors.append((v, beta, k))

        if k + 1 < n:
            # Downdate residual column norms after the orthogonalization step.
            trailing = Q_factor_input[k, k + 1 :]
            col_norms_sq[k + 1 :] = np.maximum(col_norms_sq[k + 1 :] - trailing ** 2, 0.0)

    R = np.triu(Q_factor_input[:n, :n])

    # Accumulate thin Q by applying reflectors in reverse to [I_n; 0].
    Q = np.zeros((m, n))
    Q[:n, :] = np.eye(n)
    for v, beta, k in reversed(reflectors):
        apply_householder_left(Q, v, beta, k, 0)

    P = np.eye(n)[:, perm]
    return Q, R, P


def svd_tall(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD of A with m >= n: A ≈ U diag(s) V^T."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    if m < n:
        raise ValueError("svd_tall expects m >= n")

    B, H = bidiagonalize(A)
    diag, off = bidiagonal_gram(B)
    eigenvalues, Q_tilde = tridiagonal_qr_eigen(diag, off)
    eigenvalues = np.maximum(eigenvalues, 0.0)

    Q = H @ Q_tilde
    C = A @ Q
    U, R, P = column_pivoted_qr(C)

    singular_values = np.abs(np.diag(R)).copy()
    # Keep left vectors consistent with non-negative singular values.
    for i in range(n):
        if R[i, i] < 0.0:
            U[:, i] *= -1.0

    V = Q @ P

    order = np.argsort(-singular_values)
    return U[:, order], singular_values[order], V[:, order]


def svd(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD A ≈ U diag(s) V^T for a real matrix of any shape."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("SVD expects a 2-D matrix")

    m, n = A.shape
    if m >= n:
        return svd_tall(A)

    U_t, s, V_t = svd_tall(A.T)
    # A^T ≈ U_t S V_t^T  =>  A ≈ V_t S U_t^T
    return V_t, s, U_t


def compress_triplets(
    U: np.ndarray, s: np.ndarray, V: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the first k singular triplets (u_i, sigma_i, v_i)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    k = min(k, s.size)
    return U[:, :k].copy(), s[:k].copy(), V[:, :k].copy()


def reconstruct_from_triplets(U_k: np.ndarray, s_k: np.ndarray, V_k: np.ndarray) -> np.ndarray:
    """Reconstruct A_k = sum_{i=1}^k sigma_i u_i v_i^T from selected triplets."""
    if s_k.size == 0:
        return np.zeros((U_k.shape[0], V_k.shape[0]))
    A_k = np.zeros((U_k.shape[0], V_k.shape[0]))
    for i, sigma in enumerate(s_k):
        A_k += sigma * np.outer(U_k[:, i], V_k[:, i])
    return A_k


def compress_and_reconstruct(
    A: np.ndarray, k: int
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Full M2 pipeline: handwritten SVD, keep k triplets, reconstruct A_k."""
    U, s, V = svd(A)
    triplets = compress_triplets(U, s, V, k)
    A_k = reconstruct_from_triplets(*triplets)
    return A_k, triplets


def storage_entries(m: int, n: int, k: int) -> int:
    """Number of stored scalars for a rank-k triplet representation."""
    return k * (m + n + 1)


def relative_frobenius_error(A: np.ndarray, A_k: np.ndarray) -> float:
    denom = np.linalg.norm(A, ord="fro")
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(A - A_k, ord="fro") / denom)

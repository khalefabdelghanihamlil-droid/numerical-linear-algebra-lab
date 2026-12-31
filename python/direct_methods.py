import numpy as np
from .utils import validate_system, validate_square_matrix

def gaussian_elimination(A, b):
    A, b = validate_system(A, b)
    n = len(b)
    Ab = np.hstack([A, b.reshape(n, 1)]).astype(float)

    for i in range(n):
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        if abs(Ab[max_row, i]) < 1e-12:
            raise ValueError("Matrice singulière")

        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]]

        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i]

    return x

def gauss_jordan(A, b):
    A, b = validate_system(A, b)
    n = len(b)
    Ab = np.hstack([A, b.reshape(n, 1)]).astype(float)

    for i in range(n):
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        if abs(Ab[max_row, i]) < 1e-12:
            raise ValueError("Matrice singulière")

        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]]

        Ab[i] /= Ab[i, i]

        for j in range(n):
            if j != i:
                Ab[j] -= Ab[j, i] * Ab[i]

    return Ab[:, -1]

def lu_decomposition(A):
    A = validate_square_matrix(A)
    n = A.shape[0]
    L = np.eye(n)
    U = np.zeros((n, n))

    for i in range(n):
        for k in range(i, n):
            s = sum(L[i, j] * U[j, k] for j in range(i))
            U[i, k] = A[i, k] - s

        for k in range(i + 1, n):
            s = sum(L[k, j] * U[j, i] for j in range(i))
            if abs(U[i, i]) < 1e-12:
                raise ValueError("Pivot nul")
            L[k, i] = (A[k, i] - s) / U[i, i]

    return L, U

def solve_lu(A, b):
    A, b = validate_system(A, b)
    n = len(b)
    L, U = lu_decomposition(A)

    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - sum(L[i, j] * y[j] for j in range(i))

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(U[i, j] * x[j] for j in range(i + 1, n))) / U[i, i]

    return x

def cholesky_decomposition(A):
    A = validate_square_matrix(A)
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("Matrice non symétrique")

    n = A.shape[0]
    L = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                val = A[i, i] - s
                if val <= 0:
                    raise ValueError("Matrice non définie positive")
                L[i, j] = np.sqrt(val)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]

    return L

def solve_cholesky(A, b):
    A, b = validate_system(A, b)
    n = len(b)
    L = cholesky_decomposition(A)

    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - sum(L[i, j] * y[j] for j in range(i))) / L[i, i]

    L_t = L.T
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L_t[i, j] * x[j] for j in range(i + 1, n))) / L_t[i, i]

    return x

def power_iteration(A, max_iter=1000, tol=1e-6):
    A = validate_square_matrix(A)
    n = A.shape[0]
    x = np.ones(n)
    x = x / np.linalg.norm(x)

    eigenvalue = 0.0
    for _ in range(max_iter):
        y = np.dot(A, x)
        new_eigenvalue = np.dot(x, y)
        y_norm = np.linalg.norm(y)
        if y_norm < 1e-12:
            raise ValueError("Zero vector in power iteration")
        x_new = y / y_norm

        if np.max(np.abs(x_new - x)) < tol:
            return new_eigenvalue, x_new

        x = x_new
        eigenvalue = new_eigenvalue

    return eigenvalue, x

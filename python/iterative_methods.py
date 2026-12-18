import numpy as np
from .utils import validate_system

def jacobi(A, b, x0=None, max_iter=1000, tol=1e-6):
    A, b = validate_system(A, b)
    n = len(b)

    for i in range(n):
        if abs(A[i, i]) < 1e-12:
            raise ValueError("Élément diagonal nul")

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)

    for iteration in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i, i]

        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new, iteration + 1

        x = x_new

    raise RuntimeError("Non convergence")

def gauss_seidel(A, b, x0=None, max_iter=1000, tol=1e-6):
    A, b = validate_system(A, b)
    n = len(b)

    for i in range(n):
        if abs(A[i, i]) < 1e-12:
            raise ValueError("Élément diagonal nul")

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)

    for iteration in range(max_iter):
        x_old = np.copy(x)
        for i in range(n):
            s1 = sum(A[i, j] * x[j] for j in range(i))
            s2 = sum(A[i, j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i, i]

        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x, iteration + 1

    raise RuntimeError("Non convergence")

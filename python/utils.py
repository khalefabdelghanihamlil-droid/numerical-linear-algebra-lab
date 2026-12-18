import numpy as np

def validate_square_matrix(A):
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("La matrice doit être carrée")
    return A

def validate_system(A, b):
    A = validate_square_matrix(A)
    b = np.array(b, dtype=float).flatten()
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions incompatibles")
    return A, b

def residual_norm(A, x, b):
    A = np.array(A, dtype=float)
    x = np.array(x, dtype=float).flatten()
    b = np.array(b, dtype=float).flatten()
    return float(np.linalg.norm(np.dot(A, x) - b))

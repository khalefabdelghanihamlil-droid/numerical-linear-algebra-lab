import pytest
import numpy as np
from python.direct_methods import (
    gaussian_elimination,
    gauss_jordan,
    solve_lu,
    solve_cholesky,
    power_iteration
)
from python.iterative_methods import jacobi, gauss_seidel
from python.utils import residual_norm

@pytest.fixture
def standard_system():
    A = np.array([[4.0, 1.0, 2.0],
                  [1.0, 5.0, 1.0],
                  [2.0, 1.0, 6.0]])
    b = np.array([15.0, 27.0, 38.0])
    return A, b

@pytest.fixture
def diagonally_dominant_system():
    A = np.array([[10.0, -1.0, 2.0],
                  [-1.0, 11.0, -1.0],
                  [2.0, -1.0, 10.0]])
    b = np.array([6.0, 25.0, -11.0])
    return A, b

def test_gaussian_elimination(standard_system):
    A, b = standard_system
    x_custom = gaussian_elimination(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x_custom, x_ref, atol=1e-5)
    assert residual_norm(A, x_custom, b) < 1e-8

def test_gauss_jordan(standard_system):
    A, b = standard_system
    x_custom = gauss_jordan(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x_custom, x_ref, atol=1e-5)
    assert residual_norm(A, x_custom, b) < 1e-8

def test_lu_decomposition(standard_system):
    A, b = standard_system
    x_custom = solve_lu(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x_custom, x_ref, atol=1e-5)
    assert residual_norm(A, x_custom, b) < 1e-8

def test_cholesky_decomposition(standard_system):
    A, b = standard_system
    A_sym = 0.5 * (A + A.T) + np.diag([5.0, 5.0, 5.0])
    x_custom = solve_cholesky(A_sym, b)
    x_ref = np.linalg.solve(A_sym, b)
    assert np.allclose(x_custom, x_ref, atol=1e-5)
    assert residual_norm(A_sym, x_custom, b) < 1e-8

def test_jacobi(diagonally_dominant_system):
    A, b = diagonally_dominant_system
    x_custom, iters = jacobi(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x_custom, x_ref, atol=1e-4)
    assert residual_norm(A, x_custom, b) < 1e-5

def test_gauss_seidel(diagonally_dominant_system):
    A, b = diagonally_dominant_system
    x_custom, iters = gauss_seidel(A, b)
    x_ref = np.linalg.solve(A, b)
    assert np.allclose(x_custom, x_ref, atol=1e-4)
    assert residual_norm(A, x_custom, b) < 1e-5

def test_singular_matrix():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    b = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        gaussian_elimination(A, b)

def test_cholesky_non_spd():
    A = np.array([[-1.0, 0.0], [0.0, -1.0]])
    b = np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        solve_cholesky(A, b)

def test_power_iteration():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    val, vec = power_iteration(A)
    eigenvalues, eigenvectors = np.linalg.eig(A)
    max_eig = np.max(np.abs(eigenvalues))
    assert np.isclose(abs(val), max_eig, atol=1e-4)
    assert np.allclose(np.abs(np.dot(A, vec)), abs(val) * np.abs(vec), atol=1e-4)

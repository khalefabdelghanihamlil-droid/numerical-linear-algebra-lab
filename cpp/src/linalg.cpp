#include "../include/linalg.hpp"
#include <algorithm>
#include <iomanip>

namespace linalg {

void validateSquareMatrix(const Matrix& A) {
    size_t n = A.size();
    if (n == 0 || A[0].size() != n) {
        throw std::invalid_argument("Matrice non carrée");
    }
}

void validateSystem(const Matrix& A, const Vector& b) {
    validateSquareMatrix(A);
    if (A.size() != b.size()) {
        throw std::invalid_argument("Dimensions incompatibles");
    }
}

Vector gaussianElimination(Matrix A, Vector b) {
    validateSystem(A, b);
    int n = b.size();

    for (int i = 0; i < n; ++i) {
        int maxRow = i;
        for (int k = i + 1; k < n; ++k) {
            if (std::abs(A[k][i]) > std::abs(A[maxRow][i])) {
                maxRow = k;
            }
        }

        if (std::abs(A[maxRow][i]) < 1e-12) {
            throw std::runtime_error("Matrice singulière");
        }

        if (maxRow != i) {
            std::swap(A[i], A[maxRow]);
            std::swap(b[i], b[maxRow]);
        }

        for (int j = i + 1; j < n; ++j) {
            double factor = A[j][i] / A[i][i];
            for (int k = i; k < n; ++k) {
                A[j][k] -= factor * A[i][k];
            }
            b[j] -= factor * b[i];
        }
    }

    Vector x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j) {
            sum += A[i][j] * x[j];
        }
        x[i] = (b[i] - sum) / A[i][i];
    }
    return x;
}

Vector gaussJordan(Matrix A, Vector b) {
    validateSystem(A, b);
    int n = b.size();
    Matrix Ab(n, Vector(n + 1));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) Ab[i][j] = A[i][j];
        Ab[i][n] = b[i];
    }

    for (int i = 0; i < n; ++i) {
        int maxRow = i;
        for (int k = i + 1; k < n; ++k) {
            if (std::abs(Ab[k][i]) > std::abs(Ab[maxRow][i])) {
                maxRow = k;
            }
        }

        if (std::abs(Ab[maxRow][i]) < 1e-12) {
            throw std::runtime_error("Matrice singulière");
        }

        if (maxRow != i) {
            std::swap(Ab[i], Ab[maxRow]);
        }

        double pivot = Ab[i][i];
        for (int k = i; k <= n; ++k) {
            Ab[i][k] /= pivot;
        }

        for (int j = 0; j < n; ++j) {
            if (j != i) {
                double factor = Ab[j][i];
                for (int k = i; k <= n; ++k) {
                    Ab[j][k] -= factor * Ab[i][k];
                }
            }
        }
    }

    Vector x(n);
    for (int i = 0; i < n; ++i) {
        x[i] = Ab[i][n];
    }
    return x;
}

std::pair<double, Vector> powerIteration(const Matrix& A, int maxIter, double tol) {
    validateSquareMatrix(A);
    int n = A.size();
    Vector x(n, 1.0);
    double norm = 0.0;
    for (double val : x) norm += val * val;
    norm = std::sqrt(norm);
    for (double& val : x) val /= norm;

    double eigenvalue = 0.0;

    for (int iter = 0; iter < maxIter; ++iter) {
        Vector y(n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                y[i] += A[i][j] * x[j];
            }
        }

        double newEigenvalue = 0.0;
        double xNorm = 0.0;
        for (int i = 0; i < n; ++i) {
            newEigenvalue += x[i] * y[i];
            xNorm += y[i] * y[i];
        }
        xNorm = std::sqrt(xNorm);

        if (xNorm < 1e-12) {
            throw std::runtime_error("Zero vector in power iteration");
        }

        Vector xNew(n);
        for (int i = 0; i < n; ++i) {
            xNew[i] = y[i] / xNorm;
        }

        double diff = 0.0;
        for (int i = 0; i < n; ++i) {
            diff = std::max(diff, std::abs(xNew[i] - x[i]));
        }

        x = xNew;
        eigenvalue = newEigenvalue;

        if (diff < tol) {
            return {eigenvalue, x};
        }
    }
    return {eigenvalue, x};
}

std::pair<Matrix, Matrix> luDecomposition(const Matrix& A) {
    validateSquareMatrix(A);
    int n = A.size();
    Matrix L(n, Vector(n, 0.0));
    Matrix U(n, Vector(n, 0.0));

    for (int i = 0; i < n; ++i) {
        L[i][i] = 1.0;
        for (int k = i; k < n; ++k) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j) sum += L[i][j] * U[j][k];
            U[i][k] = A[i][k] - sum;
        }

        for (int k = i + 1; k < n; ++k) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j) sum += L[k][j] * U[j][i];
            if (std::abs(U[i][i]) < 1e-12) throw std::runtime_error("Pivot nul");
            L[k][i] = (A[k][i] - sum) / U[i][i];
        }
    }
    return {L, U};
}

Vector solveLU(const Matrix& A, const Vector& b) {
    validateSystem(A, b);
    int n = b.size();
    auto [L, U] = luDecomposition(A);

    Vector y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < i; ++j) sum += L[i][j] * y[j];
        y[i] = b[i] - sum;
    }

    Vector x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j) sum += U[i][j] * x[j];
        x[i] = (y[i] - sum) / U[i][i];
    }
    return x;
}

Matrix choleskyDecomposition(const Matrix& A) {
    validateSquareMatrix(A);
    int n = A.size();
    Matrix L(n, Vector(n, 0.0));

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int k = 0; k < j; ++k) sum += L[i][k] * L[j][k];

            if (i == j) {
                double val = A[i][i] - sum;
                if (val <= 0.0) throw std::runtime_error("Matrice non définie positive");
                L[i][j] = std::sqrt(val);
            } else {
                L[i][j] = (A[i][j] - sum) / L[j][j];
            }
        }
    }
    return L;
}

Vector solveCholesky(const Matrix& A, const Vector& b) {
    validateSystem(A, b);
    int n = b.size();
    Matrix L = choleskyDecomposition(A);

    Vector y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < i; ++j) sum += L[i][j] * y[j];
        y[i] = (b[i] - sum) / L[i][i];
    }

    Vector x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j) sum += L[j][i] * x[j];
        x[i] = (y[i] - sum) / L[i][i];
    }
    return x;
}

std::pair<Vector, int> jacobi(const Matrix& A, const Vector& b, int maxIter, double tol) {
    validateSystem(A, b);
    int n = b.size();
    Vector x(n, 0.0);
    Vector xNew(n, 0.0);

    for (int iter = 0; iter < maxIter; ++iter) {
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                if (j != i) sum += A[i][j] * x[j];
            }
            xNew[i] = (b[i] - sum) / A[i][i];
        }

        double diff = 0.0;
        for (int i = 0; i < n; ++i) {
            diff = std::max(diff, std::abs(xNew[i] - x[i]));
        }

        if (diff < tol) return {xNew, iter + 1};
        x = xNew;
    }
    throw std::runtime_error("Non convergence");
}

std::pair<Vector, int> gaussSeidel(const Matrix& A, const Vector& b, int maxIter, double tol) {
    validateSystem(A, b);
    int n = b.size();
    Vector x(n, 0.0);

    for (int iter = 0; iter < maxIter; ++iter) {
        Vector xOld = x;
        for (int i = 0; i < n; ++i) {
            double sum1 = 0.0, sum2 = 0.0;
            for (int j = 0; j < i; ++j) sum1 += A[i][j] * x[j];
            for (int j = i + 1; j < n; ++j) sum2 += A[i][j] * xOld[j];
            x[i] = (b[i] - sum1 - sum2) / A[i][i];
        }

        double diff = 0.0;
        for (int i = 0; i < n; ++i) {
            diff = std::max(diff, std::abs(x[i] - xOld[i]));
        }

        if (diff < tol) return {x, iter + 1};
    }
    throw std::runtime_error("Non convergence");
}

double residualNorm(const Matrix& A, const Vector& x, const Vector& b) {
    int n = b.size();
    double normSq = 0.0;
    for (int i = 0; i < n; ++i) {
        double ax = 0.0;
        for (int j = 0; j < n; ++j) ax += A[i][j] * x[j];
        double diff = ax - b[i];
        normSq += diff * diff;
    }
    return std::sqrt(normSq);
}

void printMatrix(const Matrix& A) {
    for (const auto& row : A) {
        for (double val : row) std::cout << std::setw(8) << std::fixed << std::setprecision(3) << val << " ";
        std::cout << "\n";
    }
}

void printVector(const Vector& v) {
    std::cout << "[ ";
    for (double val : v) std::cout << std::fixed << std::setprecision(4) << val << " ";
    std::cout << "]\n";
}

}

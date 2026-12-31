#ifndef LINALG_HPP
#define LINALG_HPP

#include <vector>
#include <iostream>
#include <cmath>
#include <stdexcept>

namespace linalg {

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

void validateSquareMatrix(const Matrix& A);
void validateSystem(const Matrix& A, const Vector& b);

Vector gaussianElimination(Matrix A, Vector b);
Vector gaussJordan(Matrix A, Vector b);
std::pair<Matrix, Matrix> luDecomposition(const Matrix& A);
Vector solveLU(const Matrix& A, const Vector& b);
Matrix choleskyDecomposition(const Matrix& A);
Vector solveCholesky(const Matrix& A, const Vector& b);
std::pair<double, Vector> powerIteration(const Matrix& A, int maxIter = 1000, double tol = 1e-6);

std::pair<Vector, int> jacobi(const Matrix& A, const Vector& b, int maxIter = 1000, double tol = 1e-6);
std::pair<Vector, int> gaussSeidel(const Matrix& A, const Vector& b, int maxIter = 1000, double tol = 1e-6);

double residualNorm(const Matrix& A, const Vector& x, const Vector& b);
void printMatrix(const Matrix& A);
void printVector(const Vector& v);

}

#endif

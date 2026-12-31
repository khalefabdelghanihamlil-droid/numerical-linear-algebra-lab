#include "../include/linalg.hpp"
#include <iostream>

int main() {
    std::cout << "=== Numerical Linear Algebra Lab - C++ Demo ===\n\n";

    linalg::Matrix A = {
        {4.0, 1.0, 2.0},
        {1.0, 5.0, 1.0},
        {2.0, 1.0, 6.0}
    };
    linalg::Vector b = {15.0, 27.0, 38.0};

    std::cout << "Matrice A :\n";
    linalg::printMatrix(A);
    std::cout << "Vecteur b :\n";
    linalg::printVector(b);

    try {
        auto x_gauss = linalg::gaussianElimination(A, b);
        std::cout << "\nSolution (Élimination de Gauss) : ";
        linalg::printVector(x_gauss);
        std::cout << "Norme du résidu : " << linalg::residualNorm(A, x_gauss, b) << "\n";

        auto x_lu = linalg::solveLU(A, b);
        std::cout << "Solution (Décomposition LU)     : ";
        linalg::printVector(x_lu);

        linalg::Matrix A_sym = {
            {4.0, 1.0, 0.0},
            {1.0, 4.0, 1.0},
            {0.0, 1.0, 4.0}
        };
        linalg::Vector b_sym = {5.0, 6.0, 5.0};
        auto x_chol = linalg::solveCholesky(A_sym, b_sym);
        std::cout << "Solution (Cholesky)             : ";
        linalg::printVector(x_chol);

        auto [x_jac, it_jac] = linalg::jacobi(A_sym, b_sym);
        std::cout << "Solution (Jacobi, " << it_jac << " itérations) : ";
        linalg::printVector(x_jac);

        auto [x_gs, it_gs] = linalg::gaussSeidel(A_sym, b_sym);
        std::cout << "Solution (Gauss-Seidel, " << it_gs << " itérations) : ";
        linalg::printVector(x_gs);

        auto x_gj = linalg::gaussJordan(A, b);
        std::cout << "Solution (Gauss-Jordan)         : ";
        linalg::printVector(x_gj);

        auto [eigenval, eigenvec] = linalg::powerIteration(A_sym);
        std::cout << "Valeur propre dominante         : " << eigenval << "\n";
        std::cout << "Vecteur propre associé          : ";
        linalg::printVector(eigenvec);

    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
    }

    return 0;
}

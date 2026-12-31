# 🧮 Numerical Linear Algebra Lab

Bibliothèque de calcul scientifique et d'algèbre linéaire numérique implémentée *from scratch* en **Python** et **C++17**, développée dans le cadre des travaux pratiques et projets académiques (L3 Informatique, Université de Boumerdès).

---

## 📂 Structure du Projet

```text
numerical-linear-algebra-lab/
├── cpp/
│   ├── CMakeLists.txt
│   ├── include/
│   │   └── linalg.hpp
│   └── src/
│       ├── linalg.cpp
│       └── main.cpp
├── python/
│   ├── __init__.py
│   ├── direct_methods.py
│   ├── iterative_methods.py
│   └── utils.py
├── examples/
│   ├── electrical_circuit.py
│   └── data_science_connection.py
├── benchmarks/
│   └── benchmark.py
└── tests/
    └── test_python_linalg.py
```

---

## ⚙️ Méthodes Implémentées

### 1. Méthodes Directes
- **Élimination de Gauss** (avec pivot partiel)
- **Gauss-Jordan**
- **Décomposition LU** ($A = LU$)
- **Décomposition de Cholesky** ($A = LL^T$ pour matrices symétriques définies positives)

### 2. Méthodes Itératives
- **Méthode de Jacobi**
- **Méthode de Gauss-Seidel**

### 3. Valeurs Propres & Vecteurs Propres
- **Méthode de la puissance** (calcul de la valeur propre dominante et du vecteur propre associé)

---

## 🚀 Utilisation

### Exécution en Python
```bash
python -m pytest tests/test_python_linalg.py
```

### Compilation et Exécution en C++
```bash
cd cpp
mkdir build && cd build
cmake ..
make
./linalg_lab
```
*(Ou compilation directe avec g++)* :
```bash
g++ -std=c++17 cpp/src/main.cpp cpp/src/linalg.cpp -o main
./main
```

---

**Auteur :** Abdelghani Hamlil — Université de Boumerdès (L3 Informatique)

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <stdexcept>

using namespace std;

class Matrix {
private:
    int n;
    vector<vector<double>> data;

public:
    Matrix(int size) : n(size) {
        data.resize(n, vector<double>(n, 0.0));
    }

    Matrix(const vector<vector<double>>& input_data) {
        n = input_data.size();
        if (n == 0 || input_data[0].size() != n) {
            throw invalid_argument("The matrix must be square");
        }
        data = input_data;
    }

    static Matrix identity(int size) {
        Matrix res(size);
        for (int i = 0; i < size; ++i) res.data[i][i] = 1.0;
        return res;
    }

    int getSize() const { return n; }

    double& at(int r, int c) { return data[r][c]; }
    const double& at(int r, int c) const { return data[r][c]; }


    vector<double> operator*(const vector<double>& vec) const {
        if (vec.size() != n) throw invalid_argument("The size of the vector does not correspond to the matrix");
        vector<double> res(n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                res[i] += data[i][j] * vec[j];
            }
        }
        return res;
    }

    Matrix operator*(const Matrix& other) const {
        if (n != other.n) throw invalid_argument("The dimensions of the matrices do not match");
        Matrix res(n);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < n; ++k) {
                for (int j = 0; j < n; ++j) {
                    res.data[i][j] += data[i][k] * other.data[k][j];
                }
            }
        }
        return res;
    }

    Matrix operator+(const Matrix& other) const {
        if (n != other.n) throw invalid_argument("Matrix dimensions do not match for addition");
        Matrix res(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                res.data[i][j] = data[i][j] + other.data[i][j];
            }
        }
        return res;
    }

    Matrix operator-(const Matrix& other) const {
        if (n != other.n) throw invalid_argument("Matrix dimensions do not match for subtraction");
        Matrix res(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                res.data[i][j] = data[i][j] - other.data[i][j];
            }
        }
        return res;
    }

    void print(const string& name) const {
        cout << "Matrix " << name << ":" << endl;
        for (const auto& row : data) {
            for (double val : row) {
                if (abs(val) < 1e-9) val = 0;
                cout << setw(10) << setprecision(4) << val << " ";
            }
            cout << endl;
        }
        cout << endl;
    }
};

struct LUPResult {
    Matrix L;
    Matrix U;
    Matrix P;
    int num_permutations;

    LUPResult(int n) : L(n), U(n), P(n), num_permutations(0) {}
};

LUPResult LUPDecompose(const Matrix& A) {
    int n = A.getSize();
    Matrix C = A;
    Matrix P = Matrix::identity(n);
    int swaps = 0;

    for (int i = 0; i < n; ++i) {
        double maxVal = 0.0;
        int pivotRow = i;

        for (int k = i; k < n; ++k) {
            if (abs(C.at(k, i)) > maxVal) {
                maxVal = abs(C.at(k, i));
                pivotRow = k;
            }
        }

        if (maxVal < 1e-9) {
            throw runtime_error("The matrix is singular (degenerate), no solution exists.");
        }

        if (pivotRow != i) {
            for (int j = 0; j < n; ++j) {
                swap(C.at(i, j), C.at(pivotRow, j));
                swap(P.at(i, j), P.at(pivotRow, j));
            }
            swaps++;
        }

        for (int j = i + 1; j < n; ++j) {
            C.at(j, i) /= C.at(i, i);
            for (int k = i + 1; k < n; ++k) {
                C.at(j, k) -= C.at(j, i) * C.at(i, k);
            }
        }
    }

    LUPResult res(n);
    res.P = P;
    res.num_permutations = swaps;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i > j) {
                res.L.at(i, j) = C.at(i, j);
                res.U.at(i, j) = 0.0;
            }
            else if (i == j) {
                res.L.at(i, j) = 1.0;
                res.U.at(i, j) = C.at(i, j);
            }
            else {
                res.L.at(i, j) = 0.0;
                res.U.at(i, j) = C.at(i, j);
            }
        }
    }
    return res;
}

vector<double> solveSystem(const Matrix& A, const vector<double>& b) {
    int n = A.getSize();
    LUPResult lup = LUPDecompose(A);

    vector<double> b_prime = lup.P * b;

    vector<double> y(n);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < i; ++j) {
            sum += lup.L.at(i, j) * y[j];
        }
        y[i] = b_prime[i] - sum;
    }

    vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j) {
            sum += lup.U.at(i, j) * x[j];
        }
        x[i] = (y[i] - sum) / lup.U.at(i, i);
    }
    return x;
}

int main() {
    vector<vector<double>> dataA = {
        {4, -1, 0, 2, 1, 0},
        {-1, 4, -1, 9, 1, 2},
        {0, -1, 0, 1, 2, 1},
        {2, 0, 1, 3, -1, 0},
        {1, 1, 0, -1, 5, -1},
        {1, 2, 1, 0, -1, 5}
    };

    vector<double> b = { 1, 2, 9, 4, 1, 1 };

    try {
        Matrix A(dataA);

        cout << "Check oper:" << endl;
        Matrix B = Matrix::identity(6);
        Matrix C = A + A;
        Matrix D = A * A;
        Matrix E = A - B;
        C.print("C = A + A");
        D.print("D = A * A");
        E.print("E = A - Identity");

        cout << "LUP" << endl;
        cout << "Initial data:" << endl;
        A.print("A");

        cout << "Vector b: ";
        for (auto v : b) cout << v << " ";
        cout << endl << endl;

        vector<double> x = solveSystem(A, b);

        cout << "Found solution x:" << endl;
        for (int i = 0; i < x.size(); ++i) {
            cout << "x[" << i << "] = " << x[i] << endl;
        }
        cout << endl;

        cout << "Check (A * x) " << endl;
        vector<double> check = A * x;

        cout << "Result of A*x: ";
        for (int i = 0; i < check.size(); ++i) {
            cout << setprecision(4) << check[i] << " ";
        }
        cout << endl;

        cout << "Expected:  ";
        for (auto v : b) cout << v << " ";
        cout << endl;

    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
    }

    return 0;
}
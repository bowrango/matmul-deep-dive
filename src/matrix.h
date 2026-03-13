#pragma once
#include <vector>
#include <cassert>
#include <random>

template<typename T>
class Matrix {
public:
    Matrix() : N(0), M(0) {}

    Matrix(size_t r, size_t c)
        : N(r), M(c), vals(r * c) {}

    Matrix(size_t r, size_t c, const T& val)
        : N(r), M(c), vals(r * c, val) {}

    Matrix(size_t r, size_t c, T min, T max)
        : N(r), M(c), vals(r * c)
    {
        std::mt19937 gen(0);
        std::uniform_real_distribution<T> dist(min, max);

        for (auto& v : vals)
            v = dist(gen);
    }

    size_t rows() const { return N; }
    size_t cols() const { return M; }

    T& operator()(size_t i, size_t j) {
        assert(i < N && j < M);
        return vals[i * M + j];
    }

    const T& operator()(size_t i, size_t j) const {
        assert(i < N && j < M);
        return vals[i * M + j];
    }

    T* data() { return vals.data(); }
    const T* data() const { return vals.data(); }

private:
    size_t N; // rows
    size_t M; // cols
    std::vector<T> vals; // data
};
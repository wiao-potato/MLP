#ifndef MATRIX_HPP
#define MATRIX_HPP

#pragma once
#include <vector>
#include <stdexcept>
#include <random>
#include <cassert>

/**
 * 矩阵类
 */
class Matrix
{
private:
    // 矩阵数据
    std::vector<std::vector<double>> data;
    // 矩阵行数
    size_t rows;
    // 矩阵列数
    size_t cols;

public:
    // 构造函数
    Matrix(size_t r, size_t c) : rows(r), cols(c)
    {
        data.resize(r, std::vector<double>(c, 0.0));
    }

    size_t getRows() const { return rows; }

    size_t getCols() const { return cols; }

    double &operator()(size_t i, size_t j)
    {
        if (i >= rows || j >= cols)
        {
            throw std::out_of_range("Matrix index out of range");
        }
        return data[i][j];
    }

    const double &operator()(size_t i, size_t j) const
    {
        if (i >= rows || j >= cols)
        {
            throw std::out_of_range("Matrix index out of range");
        }
        return data[i][j];
    }

    // 矩阵填充随机值
    Matrix &fillRandom(double min = -1.0, double max = 1.0)
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dist(min, max);

        for (size_t i = 0; i < (*this).getRows(); ++i)
        {
            for (size_t j = 0; j < (*this).getCols(); ++j)
            {
                (*this)(i, j) = dist(gen);
            }
        }
        return *this;
    }

    // 矩阵与标量相乘
    Matrix operator*(double scalar) const
    {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
        {
            for (size_t j = 0; j < cols; ++j)
            {
                result(i, j) = (*this)(i, j) * scalar;
            }
        }
        return result;
    }

    // 矩阵与标量相乘赋值
    Matrix &operator*=(double scalar)
    {
        for (size_t i = 0; i < rows; ++i)
        {
            for (size_t j = 0; j < cols; ++j)
            {
                (*this)(i, j) *= scalar;
            }
        }
        return *this;
    }
};

#endif
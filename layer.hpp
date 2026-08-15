#ifndef LAYER_HPP
#define LAYER_HPP

#pragma once
#include <vector>
#include <functional>
#include <cmath>
#include <stdexcept>

// 激活函数类型定义
using ActivationFunction = std::function<double(double)>;

namespace Activation
{
    /**
     * ReLU激活函数
      - 输入：一个实数x
      - 输出：如果x大于0，则返回x；否则返回0
     */
    inline double relu(double x) { return x > 0.0 ? x : 0.0; }

    /**
     * ReLU激活函数的导数
      - 输入：一个实数x
      - 输出：如果x大于0，则返回1；否则返回0
     */
    inline double reluDerivative(double x) { return x > 0.0 ? 1.0 : 0.0; }

    /**
     * Sigmoid激活函数
      - 输入：一个实数x
      - 输出：返回1 / (1 + exp(-x))
     */
    inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

    /**
     * Sigmoid激活函数的导数
      - 输入：一个实数x
      - 输出：返回sigmoid(x) * (1 - sigmoid(x))
     */
    inline double sigmoidDerivative(double x)
    {
        double s = sigmoid(x);
        return s * (1.0 - s);
    }
}

// 激活函数类型枚举
enum class ActivationType
{
    None,
    ReLU,
    Sigmoid
};

/**
 * 根据激活函数类型获取对应的激活函数和导数函数
 * @param type 激活函数类型
 * @return 激活函数和导数函数的对
 */
inline std::pair<ActivationFunction, ActivationFunction> getActivationPair(ActivationType type)
{
    using namespace Activation;
    switch (type)
    {
    case ActivationType::ReLU:
        return {relu, reluDerivative};
    case ActivationType::Sigmoid:
        return {sigmoid, sigmoidDerivative};
    case ActivationType::None:
    default:
        return {ActivationFunction{}, ActivationFunction{}};
    }
}

/**
 * 神经网络层结构体
 * 包含层的索引、大小、输出、输入、偏置和梯度等信息
 */
struct Layer
{
private:
    // 激活函数
    ActivationFunction activation;
    // 激活函数的导数
    ActivationFunction activation_derivative;

public:
    // 层索引
    int layer_index;
    // 层大小（神经元数量）
    int size;
    // 上一层激活前的输出
    std::vector<double> z;
    // 上一层激活后的输出，即当前层的输入
    std::vector<double> a;
    // 层的偏置
    std::vector<double> bias;
    // 层的梯度
    std::vector<double> gradient;

    // 构造函数
    Layer(int index, int size, ActivationType activation_type)
        : layer_index(index), size(size), z(size, 0.0), a(size, 0.0)
    {
        if (size <= 0)
        {
            throw std::invalid_argument("Layer size must be positive.");
        }
        if (index != 0)
        {
            gradient = std::vector<double>(size, 0.0);
            bias = std::vector<double>(size, 0.0);
            activation = getActivationPair(activation_type).first;
            activation_derivative = getActivationPair(activation_type).second;
        }
    }

    // 应用激活函数
    double applyActivation(double x) const
    {
        if (!activation)
        {
            throw std::runtime_error("This layer has no activation function.");
        }
        return activation(x);
    }

    // 应用激活函数的导数
    double applyActivationDerivative(double x) const
    {
        if (!activation_derivative)
        {
            throw std::runtime_error("This layer has no activation derivative function.");
        }
        return activation_derivative(x);
    }

    bool hasActivation() const { return static_cast<bool>(activation); }
    bool hasActivationDerivative() const { return static_cast<bool>(activation_derivative); }
};

#endif
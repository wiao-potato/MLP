#ifndef NEARALNETWORK_HPP
#define NEARALNETWORK_HPP

#pragma once
#include <iostream>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <chrono>
#include "layer.hpp"
#include "matrix.hpp"
#include <sstream>
#include "log.hpp"

/**
 * 神经网络类
 * 包含层和权重矩阵等信息
 */
class NeuralNetwork
{
private:
    // 神经网络层
    std::vector<Layer> layers;
    // 权重矩阵
    std::vector<Matrix> weights;

    // 连接层与权重矩阵
    void connectLayers()
    {
        for (size_t i = 0; i < layers.size() - 1; ++i)
        {
            weights.emplace_back(layers[i].size, layers[i + 1].size);
        }
    }

    // 初始化权重矩阵
    void initializeWeights()
    {
        for (auto &w : weights)
        {
            w.fillRandom();
            w *= std::sqrt(2.0 / w.getRows()); // He初始化
        }
    }

public:
    // 构造函数
    NeuralNetwork(const std::vector<Layer> &network_layers)
        : layers(network_layers)
    {
        connectLayers();
        initializeWeights();
    }

    // 前向训练
    std::vector<double> forward(const std::vector<double> &input)
    {
        if (input.size() != layers[0].size)
        {
            throw std::runtime_error("Input size does not match the size of the input layer.");
        }
        layers[0].a = input;
        for (size_t l = 0; l < layers.size() - 1; ++l)
        {
            for (size_t j = 0; j < weights[l].getCols(); ++j)
            {
                double sum = layers[l + 1].bias[j];
                for (size_t i = 0; i < weights[l].getRows(); ++i)
                {
                    sum += layers[l].a[i] * weights[l](i, j);
                }
                layers[l + 1].z[j] = sum;
                layers[l + 1].a[j] = layers[l + 1].applyActivation(sum);
            }
        }
        return layers.back().a;
    }

    std::vector<double> predict(const std::vector<double> &input)
    {
        return forward(input);
    }

    // 数据集训练
    void train(const std::vector<std::vector<double>> &input,
               const std::vector<std::vector<double>> labels,
               double learning_rate, size_t epochs, size_t batch_size = 1, bool verbose = true)
    {
        // 判断输入和标签大小是否匹配，每个输入对应一个标签
        if (input.size() != labels.size())
        {
            throw std::runtime_error("Input and Labels sizes don't match.");
        }
        if (learning_rate <= 0 || epochs <= 0 || batch_size <= 0)
        {
            throw std::runtime_error("Learning rate, epochs and batchs size must be positive.");
        }
        // 数据集大小
        size_t dataset_size = input.size();
        auto start = std::chrono::high_resolution_clock::now();
        double total_loss = 0.0;
        double base_lr = learning_rate;
        double decay_rate = 0.996;
        double min_lr = 1e-4;

        // 输出写入log
        if (verbose)
        {
            std::stringstream data;
            data << "--------------------training info--------------------\n";
            data << "learning_rate = " << learning_rate << "\t decay rate = " << (1.0 - decay_rate) * 100 << "%" << "\t EPOCHS = " << epochs << "\n";
            data << "dataset_size = " << dataset_size << "\t batch_size = " << batch_size << "\n";
            data << "\n--------------------training ... --------------------\n";
            std::cout << data.str();
            Log::log(data.str());
        }

        // 训练
        double pre_bce = 0.0;
        for (size_t epoch = 0; epoch < epochs; ++epoch)
        {
            // 防止学习率过小
            learning_rate = std::max(base_lr * std::pow(decay_rate, epoch), min_lr);
            // 每轮损失清零
            total_loss = 0.0;
            for (size_t batch = 0; batch < dataset_size; batch += batch_size)
            {
                // 处理尾部数据量不足batch_size的情况
                size_t actual_batch_size = std::min(batch_size, dataset_size - batch);
                // 创建一组batch梯度矩阵
                std::vector<Matrix> weight_batch_gradients;
                for (size_t i = 0; i < weights.size(); ++i)
                {
                    weight_batch_gradients.emplace_back(weights[i].getRows(), weights[i].getCols());
                }
                // 除输入层外每一层都有偏置项
                std::vector<std::vector<double>> bias_batch_gradients(layers.size() - 1);
                for (size_t i = 0; i < bias_batch_gradients.size(); ++i)
                {
                    bias_batch_gradients[i].resize(layers[i + 1].size, 0.0);
                }
                for (size_t k = batch; k < (batch + actual_batch_size); ++k)
                {
                    forward(input[k]);
                    Layer &output_layer = layers.back();
                    const double epsilon = 1e-7;
                    for (size_t i = 0; i < output_layer.size; ++i)
                    {
                        double y_pred = output_layer.a[i];
                        // 由于log不能对0取对数（BCE损失包括 y_pred = 0 和 y_pred = 1都会导致nan），将预测值限定在(0, 1)范围内
                        y_pred = std::min(std::max(y_pred, epsilon), 1.0 - epsilon);
                        double y_ture = labels[k][i];
                        // 使用BCE损失，L = −(y * log(y_pred) + (1−y) * log(1 − y_pred))
                        total_loss += -(y_ture * std::log(y_pred) + (1.0 - y_ture) * std::log(1.0 - y_pred));
                        output_layer.gradient[i] = y_pred - y_ture;
                    }

                    // 隐藏层误差反向传播
                    // 隐藏层个数 = 层数 - 2，2包括一个输入层和输出层
                    for (int l = static_cast<int>(layers.size()) - 2; l > 0; --l)
                    {
                        for (size_t i = 0; i < weights[l].getRows(); ++i)
                        {
                            double error = 0.0;
                            for (size_t j = 0; j < weights[l].getCols(); ++j)
                            {
                                error += layers[l + 1].gradient[j] * weights[l](i, j);
                            }
                            layers[l].gradient[i] = error * layers[l].applyActivationDerivative(layers[l].z[i]);
                        }
                    }
                    // 梯度累积
                    // 除输出层外都有梯度
                    for (int l = (static_cast<int>(layers.size()) - 2); l >= 0; --l)
                    {
                        // 激活后的值，输入层则为输入
                        const std::vector<double> &activations = (l == 0) ? input[k] : layers[l].a;
                        // 累积权重的梯度
                        for (size_t i = 0; i < weight_batch_gradients[l].getRows(); ++i)
                        {
                            for (size_t j = 0; j < weight_batch_gradients[l].getCols(); ++j)
                            {
                                weight_batch_gradients[l](i, j) += layers[l + 1].gradient[j] * activations[i];
                            }
                        }
                        // 累积偏置的梯度
                        for (size_t i = 0; i < bias_batch_gradients[l].size(); ++i)
                        {
                            bias_batch_gradients[l][i] += layers[l + 1].gradient[i];
                        }
                    }
                }
                // 更新权重和偏置
                for (int l = (static_cast<int>(layers.size() - 2)); l >= 0; --l)
                {
                    // 权重更新
                    for (size_t i = 0; i < weights[l].getRows(); ++i)
                    {
                        for (size_t j = 0; j < weights[l].getCols(); ++j)
                        {
                            weights[l](i, j) -= learning_rate * (weight_batch_gradients[l](i, j) / actual_batch_size);
                        }
                    }
                    // 偏置更新
                    for (size_t i = 0; i < layers[l + 1].size; ++i)
                    {
                        layers[l + 1].bias[i] -= learning_rate * (bias_batch_gradients[l][i] / actual_batch_size);
                    }
                }
            } // 批次循环结束
            double bce_loss = total_loss / input.size();
            // if (bce_loss - pre_bce < 1e-6 * bce_loss)
            //     std::cout << "[epoch " << epoch << "] 梯度过小，模型已收敛或局部最优\n";
            pre_bce = bce_loss;
            if (verbose && epoch % 10 == 0)
            {
                std::stringstream data;
                data << "[" << epoch << "/" << epochs << "] BCE: " << bce_loss << "\n";

                std::cout << data.str();
                Log::log(data.str());
            }
        } // epoch循环结束
        auto end = std::chrono::high_resolution_clock::now();

        if (verbose)
        {
            std::stringstream data;
            data << "--------------------training done--------------------\n";
            data << "Final BCE: " << total_loss / input.size() << "\n";
            data << "Trainning Time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " ms\n";

            std::cout << data.str();
            Log::log(data.str());
        }
    }

    // 保存模型参数
    void saveModel(const std::string &filename = "model.csv") const
    {
        std::ofstream file(filename);
        if (!file.is_open())
        {
            std::cerr << "Unable to open model file: " << filename << std::endl;
            return;
        }
        file << "type,layer,row,col,value\n";
        for (size_t l = 1; l < layers.size(); ++l)
        {
            for (size_t i = 0; i < weights[l - 1].getRows(); ++i)
            {
                for (size_t j = 0; j < weights[l - 1].getCols(); ++j)
                {
                    file << "weight," << l << "," << i << "," << j << "," << weights[l - 1](i, j) << "\n";
                }
            }
            for (size_t i = 0; i < layers[l].bias.size(); ++i)
            {
                file << "bias," << l << "," << i << ",0," << layers[l].bias[i] << "\n";
            }
        }

        std::cout << "Save model to file " << filename << std::endl;
    }

    // 加载模型参数
    void loadModel(const std::string &filename = "model.csv")
    {
        std::ifstream file(filename);
        if (!file.is_open())
        {
            std::cerr << "Unable to open model file: " << filename << std::endl;
            return;
        }
        std::string line;
        std::getline(file, line);

        while (std::getline(file, line))
        {
            std::stringstream ss(line);
            std::string type, layer_str, row_str, col_str, value_str;

            std::getline(ss, type, ',');
            std::getline(ss, layer_str, ',');
            std::getline(ss, row_str, ',');
            std::getline(ss, col_str, ',');
            std::getline(ss, value_str, ',');

            int layer = std::stoi(layer_str);
            int row = std::stoi(row_str);
            int col = std::stoi(col_str);
            double value = std::stod(value_str);

            if (type == "weight")
            {
                weights[layer - 1](row, col) = value;
            }
            else if (type == "bias")
            {
                layers[layer].bias[row] = value;
            }
        }
        file.close();
        std::cout << "Model loaded from file: " << filename << std::endl;
    }
};

#endif
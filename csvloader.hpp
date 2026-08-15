#ifndef CSVLOADER_HPP
#define CSVLOADER_HPP

#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_set>
#include <iomanip>
#include <functional>
#include <numeric>
#include <random>
#include <algorithm>
#include "log.hpp"

namespace CSV
{
    /**
     * @brief 将标签转为是否发生碰撞
     * @param label: 原标签
     * @return 碰撞标签
     */
    bool isCollisionLabel(const std::string &label);

    /**
     * @brief 从每一行解析输入和标签
     * @param line 每一行数据
     * @param features 输入特征
     * @param labels 标签值
     * @param labelMapper 标签转换函数
     * @return 是否成功解析
     */
    bool parseLine(const std::string &line, std::vector<double> &features, int &label, const std::function<int(const std::string &)> &labelMapper);

    void printClassBalance(const std::vector<std::vector<double>> labels);

    /**
     * @brief 读取数据
     */
    bool loadSensorData(const std::string &filename, std::vector<std::vector<double>> &features, std::vector<std::vector<double>> &labels, std::vector<int> &ids, const std::function<int(const std::string &)> &labelMapper);

    bool loadAndSplitSensorData(const std::string &filename, std::vector<std::vector<double>> &training_features, std::vector<std::vector<double>> &training_labels, std::vector<int> &training_ids, std::vector<std::vector<double>> &test_features, std::vector<std::vector<double>> &test_labels, std::vector<int> &test_ids, double train_ratio = 0.8, const std::function<int(const std::string &)> &labelMapper = [](const std::string &l)
                                                                                                                                                                                                                                                                                                                                                           { return isCollisionLabel(l) ? 1 : 0; });
}

#endif
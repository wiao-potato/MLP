#include "csvloader.hpp"

namespace CSV
{
    /**
     * @brief 将标签转为是否发生碰撞
     * @param label: 原标签
     * @return 碰撞标签
     */
    bool isCollisionLabel(const std::string &label)
    {
        // 非碰撞集合
        static std::unordered_set<std::string> noCollisionLabels = {
            "Move-Forward"};
        return noCollisionLabels.count(label) == 0;
    }

    /**
     * @brief 从每一行解析输入和标签
     * @param line 每一行数据
     * @param features 输入特征
     * @param labels 标签值
     * @param labelMapper 标签转换函数
     * @return 是否成功解析
     */
    bool parseLine(const std::string &line, std::vector<double> &features, int &label, const std::function<int(const std::string &)> &labelMapper)
    {
        std::istringstream ss(line);
        std::string token;
        std::vector<double> temp_features;

        for (size_t i = 0; i < 24; ++i)
        {
            if (!std::getline(ss, token, ','))
            {
                return false;
            }
            try
            {
                temp_features.push_back(std::stod(token));
            }
            catch (...)
            {
                return false;
            }
        }
        // 是否获取到标签
        if (!std::getline(ss, token))
        {
            return false;
        }
        features = std::move(temp_features);
        label = labelMapper(token);

        return true;
    }

    void printClassBalance(const std::vector<std::vector<double>> labels)
    {
        // 碰撞数量
        size_t positive = 0;
        // 非碰撞数量
        size_t negative = 0;
        for (const auto &label : labels)
        {
            if (!label.empty() && label[0] >= 0.5)
            {
                positive++;
            }
            else
            {
                negative++;
            }
        }

        size_t total = labels.size();
        double pos_percent = 100.0 * positive / total;
        double neg_percent = 100.0 * negative / total;

        std::stringstream data;
        data << "--------------------Class Balance--------------------\n";
        data << "Total samples: " << total << "\n";
        data << "Positive (Collision = 1): " << positive << " (" << pos_percent << "%)\n";
        data << "Nositive (No collision = 0): " << negative << " (" << neg_percent << "%)\n";
        data << "-----------------------------------------------------\n";

        std::cout << data.str();
        Log::log(data.str());
    }

    /**
     * @brief 读取数据
     */
    bool loadSensorData(const std::string &filename, std::vector<std::vector<double>> &features, std::vector<std::vector<double>> &labels, std::vector<int> &ids, const std::function<int(const std::string &)> &labelMapper)
    {
        std::ifstream file(filename);
        if (!file.is_open())
        {
            std::cerr << "Failed to open file: " << filename << "\n";
            return false;
        }

        std::string line;
        int line_id = 0;
        while (std::getline(file, line))
        {
            std::vector<double> sample;
            int label;
            // 若文件格式是Windows格式的，行结尾为\r\n
            // 读取的每一行末尾存在 \r，'Move-Forward\r' != 'Move-Forward'，导致所有标签都是碰撞，需要删除
            if (line.back() == '\r')
                line.pop_back();
            if (parseLine(line, sample, label, labelMapper))
            {
                features.push_back(sample);
                labels.push_back({static_cast<double>(label)});
                ids.push_back(line_id++);
            }
        }
        return !features.empty();
    }

    bool loadAndSplitSensorData(const std::string &filename, std::vector<std::vector<double>> &training_features, std::vector<std::vector<double>> &training_labels, std::vector<int> &training_ids, std::vector<std::vector<double>> &test_features, std::vector<std::vector<double>> &test_labels, std::vector<int> &test_ids, double train_ratio, const std::function<int(const std::string &)> &labelMapper)
    {
        std::vector<std::vector<double>> all_features;
        std::vector<std::vector<double>> all_labels;
        std::vector<int> all_ids;

        if (!loadSensorData(filename, all_features, all_labels, all_ids, labelMapper))
        {
            return false;
        }

        // 索引向量
        std::vector<size_t> indices(all_features.size());
        // 从0开始依次递增初始化
        std::iota(indices.begin(), indices.end(), 0);
        // 随机打乱索引
        std::mt19937 gen(std::random_device{}());
        std::shuffle(indices.begin(), indices.end(), gen);

        std::vector<std::vector<double>> features_shuffled;
        std::vector<std::vector<double>> labels_shuffled;
        std::vector<int> ids_shuffled;

        // 随机打乱后的数据
        features_shuffled.reserve(all_features.size());
        labels_shuffled.reserve(all_labels.size());
        ids_shuffled.reserve(all_ids.size());

        for (size_t i : indices)
        {
            features_shuffled.push_back(std::move(all_features[i]));
            labels_shuffled.push_back(std::move(all_labels[i]));
            ids_shuffled.push_back(all_ids[i]);
        }

        printClassBalance(labels_shuffled);

        // 训练集大小
        size_t train_size = train_ratio * features_shuffled.size();

        training_features.assign(features_shuffled.begin(), features_shuffled.begin() + train_size);
        training_labels.assign(labels_shuffled.begin(), labels_shuffled.begin() + train_size);
        training_ids.assign(ids_shuffled.begin(), ids_shuffled.begin() + train_size);

        test_features.assign(features_shuffled.begin() + train_size, features_shuffled.end());
        test_labels.assign(labels_shuffled.begin() + train_size, labels_shuffled.end());
        test_ids.assign(ids_shuffled.begin() + train_size, ids_shuffled.end());

        std::stringstream data;

        data << "Dateset split: " << train_size << " training samples, " << (features_shuffled.size() - train_size) << " test samples.\n";
        data << "--------------------training set--------------------\n";
        data << "Features: " << training_features.size() << " samples, " << (training_features.empty() ? 0 : training_features[0].size()) << " features each\n";
        data << "Labels: " << training_labels.size() << "\n";
        data << "IDs: " << training_ids.size() << "\n";
        data << "--------------------  test set  --------------------\n";
        data << "Features: " << test_features.size() << " samples, " << (test_features.empty() ? 0 : test_features[0].size()) << " features each\n";
        data << "Labels: " << test_labels.size() << "\n";
        data << "IDs: " << test_ids.size() << "\n";
        data << "----------------------------------------------------\n";

        std::cout << data.str();
        Log::log(data.str());

        return true;
    }
}

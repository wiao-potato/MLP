#include <iostream>
#include "log.hpp"

namespace Log
{
    void log(const std::string &message, const std::string &filename)
    {
        std::ofstream file(filename, std::ios::app);
        if (file.is_open())
        {
            file << message;
            file.close();
        }
        else
        {
            std::cerr << "Unable to open log file: " << filename << std::endl;
        }
    }
}

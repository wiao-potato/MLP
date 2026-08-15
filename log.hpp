#ifndef LOG_HPP
#define LOG_HPP

#pragma once
#include <string>
#include <fstream>

namespace Log
{
    void log(const std::string &message, const std::string &filename = "output/log.txt");
}

#endif
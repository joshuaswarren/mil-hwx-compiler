// lib/HWX/BinaryPoint on standard input, for tests/test_binary_point_streams.py.
//
//   get GENERATION TASKS FIRST_TASK_BYTES STREAM_HEX          -> "16 - 16"
//   set GENERATION TASKS FIRST_TASK_BYTES STREAM_HEX BITS     -> "20 - 20 STREAM_HEX"
//
// GENERATION is 13 to 18, and "-" is a task without a binary point. A refusal prints "refused: REASON",
// after a set followed by the stream as it is then.
#include "BinaryPoint.h"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ane;

namespace {

int nibble(char digit) { return digit <= '9' ? digit - '0' : digit - 'a' + 10; }

std::vector<std::uint8_t> bytes(const std::string &hex) {
    std::vector<std::uint8_t> out(hex.size() / 2);
    for (std::size_t index = 0; index != out.size(); ++index)
        out[index] = static_cast<std::uint8_t>(nibble(hex[2 * index]) << 4 | nibble(hex[2 * index + 1]));
    return out;
}

std::string hex(const std::vector<std::uint8_t> &data) {
    std::string out;
    for (const std::uint8_t byte : data) {
        out += "0123456789abcdef"[byte >> 4];
        out += "0123456789abcdef"[byte & 15];
    }
    return out;
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::string verb, text;
    int generation = 0, bits = 0;
    std::size_t tasks = 0, first = 0;
    while (std::cin >> verb >> generation >> tasks >> first >> text) {
        const bool set = verb == "set";
        if ((!set && verb != "get") || generation < 13 || generation > 18 || (set && !(std::cin >> bits))) {
            std::fputs("binary_point_driver: bad request\n", stderr);
            return 2;
        }
        const auto target = static_cast<TaskGeneration>(generation - 13);
        auto stream = bytes(text);
        try {
            const auto points = set ? setTaskBinaryPoints(target, stream, tasks, bits, first)
                                    : taskBinaryPoints(target, stream, tasks, first);
            for (std::size_t index = 0; index != points.size(); ++index)
                std::cout << (index ? " " : "") << (points[index] ? std::to_string(*points[index]) : "-");
        } catch (const std::invalid_argument &error) {
            std::cout << "refused: " << error.what();
        }
        if (set) std::cout << ' ' << hex(stream);
        std::cout << '\n';
    }
}

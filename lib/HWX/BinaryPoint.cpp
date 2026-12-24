#include "BinaryPoint.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ane {
namespace {

constexpr unsigned fieldShift = 8;
/// `MacCfg` after reset. H14 and later leave the word out when it equals this.
constexpr std::uint32_t resetMacConfig = 0x00100000;
constexpr std::uint32_t kernelFormatMask = 0x3;
constexpr std::uint32_t kernelFormatFp16 = 0x2;

std::uint32_t load(const std::vector<std::uint8_t> &stream, std::size_t offset) {
    return static_cast<std::uint32_t>(stream[offset]) |
           static_cast<std::uint32_t>(stream[offset + 1]) << 8 |
           static_cast<std::uint32_t>(stream[offset + 2]) << 16 |
           static_cast<std::uint32_t>(stream[offset + 3]) << 24;
}

void store(std::vector<std::uint8_t> &stream, std::size_t offset, std::uint32_t value) {
    for (unsigned byte = 0; byte != 4; ++byte)
        stream[offset + byte] = static_cast<std::uint8_t>(value >> (8 * byte));
}

std::uint32_t fieldMask(unsigned width) { return ((1u << width) - 1u) << fieldShift; }

[[noreturn]] void malformed(std::size_t task, const char *what) {
    throw std::invalid_argument("binary point: task " + std::to_string(task) + " " + what);
}

using Span = std::pair<std::size_t, std::size_t>; // offset, bytes

/// Header words before the first register record, without the optional extra one.
std::size_t headerWords(TaskGeneration generation) {
    switch (generation) {
        case TaskGeneration::H13: return 10;
        case TaskGeneration::H14:
        case TaskGeneration::H15: return 8;
        case TaskGeneration::H16:
        case TaskGeneration::H17:
        case TaskGeneration::H18: return 9;
    }
    throw std::invalid_argument("binary point: unknown generation");
}

/// H13 tasks are linked: word 7 holds the next task's offset, and bits 24:16 of
/// word 1 hold its size in words less one.
std::vector<Span> linkedTasks(const std::vector<std::uint8_t> &stream,
                              std::size_t taskCount, std::size_t firstTaskBytes) {
    std::vector<Span> spans;
    std::size_t offset = 0, bytes = firstTaskBytes;
    for (std::size_t task = 0; task != taskCount; ++task) {
        if (bytes % 4 || bytes < headerWords(TaskGeneration::H13) * 4 ||
            offset % 4 || offset > stream.size() || bytes > stream.size() - offset)
            malformed(task, "does not fit the stream");
        spans.push_back({offset, bytes});
        if (task + 1 == taskCount) break;
        const std::size_t next = load(stream, offset + 28);
        if (next < offset + bytes) malformed(task, "links backwards");
        bytes = (((load(stream, offset + 4) >> 16) & 0x1ff) + 1) * 4;
        offset = next;
    }
    return spans;
}

/// H14 and later tasks are 16-byte aligned and start with their own word count.
std::vector<Span> alignedTasks(TaskGeneration generation,
                               const std::vector<std::uint8_t> &stream,
                               std::size_t taskCount) {
    std::vector<Span> spans;
    std::size_t offset = 0;
    while (offset + 4 <= stream.size()) {
        const std::size_t words = (load(stream, offset) >> 16) & 0x7ff;
        if (!words) {
            offset += 16;
            continue;
        }
        const std::size_t bytes = words * 4;
        if (words < headerWords(generation) || bytes > stream.size() - offset)
            malformed(spans.size(), "does not fit the stream");
        spans.push_back({offset, bytes});
        offset = (offset + bytes + 15) & ~static_cast<std::size_t>(15);
    }
    if (spans.size() != taskCount)
        throw std::invalid_argument("binary point: stream holds " +
                                    std::to_string(spans.size()) + " tasks, not " +
                                    std::to_string(taskCount));
    return spans;
}

struct Registers {
    std::optional<std::size_t> kernelConfig, macConfig; // byte offsets in the stream
};

/// Walks one task's register records and finds the two words this file needs.
Registers findRegisters(TaskGeneration generation, const std::vector<std::uint8_t> &stream,
                        std::size_t task, Span span) {
    const auto field = binaryPointField(generation);
    const bool h13 = generation == TaskGeneration::H13;
    const std::size_t end = span.first + span.second;
    std::size_t words = headerWords(generation);
    // Both low bits of the last header word announce one more header word.
    if ((load(stream, span.first + (words - 1) * 4) & 3) == 3) ++words;
    std::size_t at = span.first + words * 4;
    Registers found;
    const auto visit = [&](std::uint32_t address, std::size_t offset) {
        if (offset + 4 > end) malformed(task, "has a truncated record");
        if (address == field.kernelConfig) found.kernelConfig = offset;
        if (address == field.macConfig) found.macConfig = offset;
    };
    while (at + 4 <= end) {
        const std::uint32_t header = load(stream, at);
        at += 4;
        if (h13) {
            const std::uint32_t base = header & 0x03ffffff;
            for (std::uint32_t index = 0; index <= header >> 26; ++index, at += 4)
                visit(base + index * 4, at);
        } else if (header & 0x80000000u) {
            const std::uint32_t base = (header & 0x7fff) * 4;
            visit(base, at);
            at += 4;
            for (std::uint32_t bit = 0; bit != 16; ++bit)
                if (header >> (15 + bit) & 1u) {
                    visit(base + (bit + 1) * 4, at);
                    at += 4;
                }
        } else {
            const std::uint32_t base = (header & 0x7fff) * 4;
            for (std::uint32_t index = 0; index <= ((header >> 15) & 0x3f); ++index, at += 4)
                visit(base + index * 4, at);
        }
    }
    return found;
}

std::vector<Span> tasks(TaskGeneration generation, const std::vector<std::uint8_t> &stream,
                        std::size_t taskCount, std::size_t firstTaskBytes) {
    return generation == TaskGeneration::H13
               ? linkedTasks(stream, taskCount, firstTaskBytes)
               : alignedTasks(generation, stream, taskCount);
}

/// Whether this task's accumulator uses a binary point. The compiler diffs
/// separate the two groups without exception: tasks with an fp16 kernel format
/// take the attribute, and PE and int8-kernel tasks do not. H14 and later may
/// leave `KernelCfg` out; a non-zero field then marks the task.
bool usesBinaryPoint(TaskGeneration generation, const std::vector<std::uint8_t> &stream,
                     const Registers &registers) {
    if (registers.kernelConfig)
        return (load(stream, *registers.kernelConfig) & kernelFormatMask) == kernelFormatFp16;
    return registers.macConfig &&
           (load(stream, *registers.macConfig) &
            fieldMask(binaryPointField(generation).width)) != 0;
}

} // namespace

BinaryPointField binaryPointField(TaskGeneration generation) {
    switch (generation) {
        case TaskGeneration::H13: return {0x0c800, 0x0c804, 5};
        case TaskGeneration::H14: return {0x0d00, 0x0d04, 5};
        case TaskGeneration::H15: return {0x4900, 0x4904, 5};
        case TaskGeneration::H16:
        case TaskGeneration::H17:
        case TaskGeneration::H18: return {0x4900, 0x4904, 6};
    }
    throw std::invalid_argument("binary point: unknown generation");
}

std::uint32_t withBinaryPoint(TaskGeneration generation, std::uint32_t macConfig, int bits) {
    if (bits < minimumBinaryPoint || bits > maximumBinaryPoint)
        throw std::invalid_argument("binary point: " + std::to_string(bits) +
                                    " is outside 4 to 31");
    const std::uint32_t mask = fieldMask(binaryPointField(generation).width);
    const auto field = static_cast<std::uint32_t>(bits - binaryPointBias) << fieldShift;
    return (macConfig & ~mask) | (field & mask);
}

int binaryPointOf(TaskGeneration generation, std::uint32_t macConfig) {
    const unsigned width = binaryPointField(generation).width;
    const int field = static_cast<int>((macConfig & fieldMask(width)) >> fieldShift);
    return (field >> (width - 1) ? field - (1 << width) : field) + binaryPointBias;
}

std::vector<std::optional<int>>
taskBinaryPoints(TaskGeneration generation, const std::vector<std::uint8_t> &stream,
                 std::size_t taskCount, std::size_t firstTaskBytes) {
    std::vector<std::optional<int>> result;
    for (const Span &span : tasks(generation, stream, taskCount, firstTaskBytes)) {
        const Registers registers = findRegisters(generation, stream, result.size(), span);
        if (!usesBinaryPoint(generation, stream, registers))
            result.push_back(std::nullopt);
        else
            result.push_back(binaryPointOf(
                generation, registers.macConfig ? load(stream, *registers.macConfig)
                                                : resetMacConfig));
    }
    return result;
}

std::vector<std::optional<int>>
setTaskBinaryPoints(TaskGeneration generation, std::vector<std::uint8_t> &stream,
                    std::size_t taskCount, int bits, std::size_t firstTaskBytes) {
    std::vector<std::size_t> offsets;
    std::vector<std::optional<int>> result;
    for (const Span &span : tasks(generation, stream, taskCount, firstTaskBytes)) {
        const Registers registers = findRegisters(generation, stream, result.size(), span);
        const bool uses = usesBinaryPoint(generation, stream, registers);
        if (uses && !registers.macConfig) malformed(result.size(), "leaves MacCfg out");
        if (uses) offsets.push_back(*registers.macConfig);
        result.push_back(uses ? std::optional<int>(bits) : std::nullopt);
    }
    // Range check first, so that a bad value is an error even with no task to set.
    withBinaryPoint(generation, resetMacConfig, bits);
    for (const std::size_t offset : offsets)
        store(stream, offset, withBinaryPoint(generation, load(stream, offset), bits));
    return result;
}

} // namespace ane

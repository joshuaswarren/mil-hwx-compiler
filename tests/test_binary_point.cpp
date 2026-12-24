// Unit tests for lib/HWX/BinaryPoint: the MacCfg field and the task walkers.
#include "BinaryPoint.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>

using namespace ane;

namespace {

void put(std::vector<std::uint8_t> &out, std::uint32_t value) {
    for (unsigned byte = 0; byte != 4; ++byte)
        out.push_back(static_cast<std::uint8_t>(value >> (8 * byte)));
}

template <typename Function> bool throws(Function function) {
    try {
        function();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

/// Ten header words and one NE record; `next` links to the following task.
std::vector<std::uint8_t> h13Task(std::uint32_t kernel, std::uint32_t mac,
                                  std::uint32_t next, bool extraHeaderWord = false) {
    std::vector<std::uint8_t> task;
    // Bits 24:16 of word 1 give the next task's words less one.
    const std::uint32_t header[10] = {0, 12u << 16, 0, 0, 0, 0, 0, next, 0,
                                      extraHeaderWord ? 0x23u : 0x21u};
    for (std::uint32_t value : header) put(task, value);
    if (extraHeaderWord) put(task, 7);
    put(task, 1u << 26 | 0x0c800); // two registers from 0x0c800
    put(task, kernel);
    put(task, mac);
    return task;
}

/// An H14-format task with one mask record: `KernelCfg` and maybe `MacCfg`.
std::vector<std::uint8_t> packedTask(std::size_t headerWords, std::uint32_t base,
                                     std::uint32_t kernel, const std::uint32_t *mac) {
    std::vector<std::uint8_t> task;
    const std::uint32_t words =
        static_cast<std::uint32_t>(headerWords + 2 + (mac ? 1 : 0));
    put(task, words << 16);
    for (std::size_t index = 1; index != headerWords; ++index) put(task, 0);
    put(task, 0x80000000u | (mac ? 1u << 15 : 0u) | base / 4);
    put(task, kernel);
    if (mac) put(task, *mac);
    while (task.size() % 16) task.push_back(0);
    return task;
}

void testField() {
    // Words from Apple's compiler (tests/fixtures/binary_point_sweep.json).
    assert(withBinaryPoint(TaskGeneration::H13, 0x00101c00, 4) == 0x00101000);
    assert(withBinaryPoint(TaskGeneration::H13, 0x00101c00, 20) == 0x00100000);
    assert(withBinaryPoint(TaskGeneration::H13, 0x00101c00, 31) == 0x00100b00);
    assert(withBinaryPoint(TaskGeneration::H16, 0x00103c00, 4) == 0x00103000);
    assert(withBinaryPoint(TaskGeneration::H18, 0x08103c00, 31) == 0x08100b00);
    assert(binaryPointOf(TaskGeneration::H14, 0x00121c0c) == 16);
    assert(binaryPointOf(TaskGeneration::H17, 0x00103c00) == 16);
    for (auto generation : {TaskGeneration::H13, TaskGeneration::H14, TaskGeneration::H15,
                            TaskGeneration::H16, TaskGeneration::H17, TaskGeneration::H18})
        for (int bits = minimumBinaryPoint; bits <= maximumBinaryPoint; ++bits) {
            const auto set = withBinaryPoint(generation, 0xffffffffu, bits);
            assert(binaryPointOf(generation, set) == bits);
            const auto mask = generation < TaskGeneration::H16 ? 0x1f00u : 0x3f00u;
            assert((set | mask) == 0xffffffffu); // no other bit moved
        }
    for (int bits : {-1, 0, 3, 32, 63})
        assert(throws([&] { withBinaryPoint(TaskGeneration::H13, 0, bits); }));
}

void testLinkedTasks() {
    // A PE task, an fp16 task and an int8-kernel task.
    auto stream = h13Task(0x80, 0x00100000, 64);
    const std::size_t first = stream.size();
    assert(first == 52);
    stream.resize(64);
    auto second = h13Task(0x00010082, 0x00101c00, 128);
    stream.insert(stream.end(), second.begin(), second.end());
    stream.resize(128);
    auto third = h13Task(0x81, 0x00100000, 0);
    stream.insert(stream.end(), third.begin(), third.end());

    auto points = taskBinaryPoints(TaskGeneration::H13, stream, 3, first);
    assert(points.size() == 3 && !points[0] && points[1] == 16 && !points[2]);
    const auto before = stream;
    const auto set = setTaskBinaryPoints(TaskGeneration::H13, stream, 3, 6, first);
    assert(set.size() == 3 && !set[0] && set[1] == 6 && !set[2]);
    assert(taskBinaryPoints(TaskGeneration::H13, stream, 3, first)[1] == 6);
    std::size_t changed = 0;
    for (std::size_t index = 0; index != stream.size(); ++index)
        changed += stream[index] != before[index];
    assert(changed == 1 && stream.size() == before.size());

    // B=20 is a zero field; the task still reads as one that uses it.
    setTaskBinaryPoints(TaskGeneration::H13, stream, 3, 20, first);
    assert(taskBinaryPoints(TaskGeneration::H13, stream, 3, first)[1] == 20);

    assert(throws([&] { taskBinaryPoints(TaskGeneration::H13, stream, 4, first); }));
    assert(throws([&] { taskBinaryPoints(TaskGeneration::H13, stream, 3, 4); }));
    auto cut = stream;
    cut.resize(cut.size() - 4);
    assert(throws([&] { taskBinaryPoints(TaskGeneration::H13, cut, 3, first); }));
    const auto untouched = stream;
    assert(throws([&] { setTaskBinaryPoints(TaskGeneration::H13, stream, 3, 32, first); }));
    assert(stream == untouched);

    auto extra = h13Task(0x82, 0x00101c0c, 0, true);
    assert(taskBinaryPoints(TaskGeneration::H13, extra, 1, extra.size())[0] == 16);
}

void testAlignedTasks() {
    struct Case { TaskGeneration generation; std::size_t header; std::uint32_t base, mac; };
    for (const Case &item : {Case{TaskGeneration::H14, 8, 0x0d00, 0x00101c00},
                             Case{TaskGeneration::H15, 8, 0x4900, 0x00101c00},
                             Case{TaskGeneration::H17, 9, 0x4900, 0x00103c00}}) {
        std::vector<std::uint8_t> stream(16, 0); // the zero-size prefix frame
        const auto append = [&](std::uint32_t kernel, const std::uint32_t *mac) {
            const auto task = packedTask(item.header, item.base, kernel, mac);
            stream.insert(stream.end(), task.begin(), task.end());
        };
        append(0x81, nullptr);
        append(0x00010082, &item.mac);
        auto points = taskBinaryPoints(item.generation, stream, 2);
        assert(!points[0] && points[1] == 16);
        const auto set = setTaskBinaryPoints(item.generation, stream, 2, 31);
        assert(!set[0] && set[1] == 31);
        assert(taskBinaryPoints(item.generation, stream, 2)[1] == 31);
        assert(throws([&] { taskBinaryPoints(item.generation, stream, 1); }));

        // Apple leaves MacCfg out at B=20: readable, but not settable in place.
        std::vector<std::uint8_t> omitted = packedTask(item.header, item.base, 0x82, nullptr);
        assert(taskBinaryPoints(item.generation, omitted, 1)[0] == 20);
        assert(throws([&] { setTaskBinaryPoints(item.generation, omitted, 1, 8); }));
    }
}

} // namespace

int main() {
    testField();
    testLinkedTasks();
    testAlignedTasks();
    std::puts("binary point: ok");
}

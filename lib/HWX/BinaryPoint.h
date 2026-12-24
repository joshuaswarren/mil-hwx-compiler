#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

/// The binary point of the ANE's fixed-point accumulator, one task at a time.
///
/// Apple's compiler takes one value per program from the private MIL attribute
/// `ANEBinaryPoint = int32(B)` and stores it in the `MacCfg` word of every
/// fp16 Neural Engine task as `B - 20` in two's complement, from bit 8 up.
/// receipts/2026-12-23-ane-binary-point holds the compiler diffs that show it
/// for H13 to H18. The hardware field is per task, so separate operations can
/// carry separate values.
namespace ane {

enum class TaskGeneration { H13, H14, H15, H16, H17, H18 };

/// The range Apple's compiler accepts; it rejects 3 and 32.
inline constexpr int minimumBinaryPoint = 4;
inline constexpr int maximumBinaryPoint = 31;
/// The value a zero field stands for.
inline constexpr int binaryPointBias = 20;

struct BinaryPointField {
    std::uint32_t kernelConfig; ///< Register of `KernelCfg`; bits 1:0 give the kernel format.
    std::uint32_t macConfig;    ///< Register of `MacCfg`, which holds the field.
    unsigned width;             ///< Field width in bits, from bit 8 up.
};

BinaryPointField binaryPointField(TaskGeneration generation);

/// `macConfig` with the field set to `bits`; every other bit is kept.
/// Throws std::invalid_argument when `bits` is outside 4 to 31.
std::uint32_t withBinaryPoint(TaskGeneration generation, std::uint32_t macConfig,
                              int bits);
int binaryPointOf(TaskGeneration generation, std::uint32_t macConfig);

/// The binary point of each task, or nullopt for a task whose accumulator does
/// not use it (a PE task, or a kernel that is not fp16). An H14 or later task
/// may leave `KernelCfg` out, and then a zero field reads as nullopt although
/// it can also mean 20. `firstTaskBytes` is read for H13 only, where a task's
/// size is stored in the task before it.
std::vector<std::optional<int>>
taskBinaryPoints(TaskGeneration generation, const std::vector<std::uint8_t> &stream,
                 std::size_t taskCount, std::size_t firstTaskBytes = 0);

/// Sets every task that uses a binary point to `bits`. Returns one entry per
/// task: `bits` where it was set, else nullopt. The stream keeps its size.
/// Throws std::invalid_argument, with the stream unchanged, when the stream
/// does not decode, `bits` is out of range, or a task leaves `MacCfg` out.
std::vector<std::optional<int>>
setTaskBinaryPoints(TaskGeneration generation,
                    std::vector<std::uint8_t> &stream,
                    std::size_t taskCount, int bits,
                    std::size_t firstTaskBytes = 0);

} // namespace ane

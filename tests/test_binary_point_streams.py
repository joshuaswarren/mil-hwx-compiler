#!/usr/bin/env python3
"""The binary point of every task descriptor in real task streams: fp16, int8 and PE tasks.

usage: test_binary_point_streams.py [DRIVER]      (default: build/binary_point_driver; make test-binary-point-streams)

lib/HWX/BinaryPoint finds MacCfg by walking a program's task stream. This test gives it the streams of Apple's
compiler and compares whole streams, so a byte that moves anywhere else fails.

- The oracle corpus: each JSON file keeps the header words, the record headers and the register values of its tasks.
  That is enough to put the stream together again. The corpus was compiled without ANEBinaryPoint, so B is 16.
- tests/fixtures/binary_point_sweep.json: the KernelCfg and MacCfg words Apple's compiler wrote for every B.

Expected values come from those files, not from the code under test. The driver needs a C++17 compiler. Nothing here
needs mil-hwxc, GNUstep or a device.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from h13_td import HEADER_WORDS, _h13_records, _packed_records  # noqa: E402

DRIVER = ROOT / "build/binary_point_driver"
TARGETS = tuple(HEADER_WORDS)
SWEEP = json.loads((ROOT / "tests/fixtures/binary_point_sweep.json").read_text())["cases"]
KERNEL_CFG = {"h13": 0xC800, "h14": 0x0D00, "h15": 0x4900, "h16": 0x4900, "h17": 0x4900, "h18": 0x4900}
RESET = 0x00100000  # H14 and later leave MacCfg out at this value
SETTINGS = range(4, 32)  # what Apple's compiler accepts
INT8, FP16 = 1, 2  # KernelCfg bits 1:0


def number(text: str | None) -> int | None:
    return None if text is None else int(text, 16)


def with_setting(word: int, target: str, bits: int) -> int:
    """MacCfg with B - 20 in two's complement from bit 8: 5 bits on H13 to H15, 6 from H16 on."""
    mask = 0x1F00 if target in ("h13", "h14", "h15") else 0x3F00
    return word & ~mask | (bits - 20) * 256 & mask


def is_fp16(kernel: int | None, mac: int | None) -> bool:
    """Of a task compiled at B = 16: H14 and later may leave KernelCfg out, but such a task writes MacCfg."""
    return mac is not None if kernel is None else kernel & 3 == FP16


class Program:
    """A task stream, and of each task its KernelCfg, its MacCfg and the offset of MacCfg in the stream."""

    def __init__(self, target: str, tasks: list[tuple[list[int], dict[int, int]]]):
        """`tasks`: the words of each task, and where in them the value of each register is."""
        self.target, self.tasks = target, []
        self.first = 4 * len(tasks[0][0]) if target == "h13" else 0
        stream = bytearray() if target == "h13" else bytearray(16)  # H14 and later start with an empty frame
        for words, where in tasks:
            kernel, mac = (where.get(KERNEL_CFG[target] + slot) for slot in (0, 4))
            self.tasks.append((None if kernel is None else words[kernel], None if mac is None else words[mac],
                               None if mac is None else len(stream) + 4 * mac))
            stream += struct.pack(f"<{len(words)}I", *words)
            if target != "h13":
                stream += bytes(-len(stream) % 16)
            elif words[7]:
                stream += bytes(words[7] - len(stream))
        self.stream = bytes(stream)

    def after(self, words: list[int | None]) -> bytes:
        """The stream with these MacCfg words in its tasks. None keeps the word."""
        stream = bytearray(self.stream)
        for (_, _, offset), word in zip(self.tasks, words, strict=True):
            if word is not None:
                struct.pack_into("<I", stream, offset, word)
        return bytes(stream)


def oracle_program(target: str, document: dict) -> Program:
    def addresses(header: tuple[int, ...], record: dict) -> tuple[int, ...]:
        words = (*header, int(record["header"], 16), *(0,) * record["count"])
        (decoded,) = _h13_records(words) if target == "h13" else _packed_records(words, target)
        return decoded["addresses"]

    tasks = []
    for task in document["task_descriptors"]:
        header, where = tuple(int(word, 16) for word in task["header_words"]), {}
        values = {int(address, 16): int(value, 16)
                  for block in task["blocks"].values() for address, value in block["words"].items()}
        words = list(header)
        for record in task["records"]:
            words.append(int(record["header"], 16))
            for address in addresses(header, record):
                where[address] = len(words)
                words.append(values[address])
        tasks.append((words, where))
    return Program(target, tasks)


def run_record(target: str, address: int, *values: int) -> list[tuple[int | None, int]]:
    """Consecutive registers: [(None, record header), (address, value), ...]."""
    count = len(values) - 1
    header = count << 26 | address if target == "h13" else count << 15 | address // 4
    return [(None, header), *((address + 4 * index, value) for index, value in enumerate(values))]


def mask_record(registers: list[tuple[int, int]]) -> list[tuple[int | None, int]]:
    """H14 and later: a first register, and a mask of those that follow within 16."""
    start = registers[0][0]
    return [(None, 1 << 31 | sum(1 << 14 + (address - start) // 4 for address, _ in registers[1:]) | start // 4), *registers]


def assemble(target: str, record_lists: list[list[list[tuple[int | None, int]]]]) -> Program:
    """A program from the records of each task, with task sizes and links."""
    tasks = []
    for records in record_lists:
        words, where = [0] * HEADER_WORDS[target], {}
        if target == "h13":
            words[9] = 0x21
        for address, value in (item for record in records for item in record):
            if address is not None:
                where[address] = len(words)
            words.append(value)
        tasks.append((words, where))
    if target != "h13":
        for words, _ in tasks:
            words[0] = len(words) << 16
        return Program(target, tasks)
    offset = 0
    for (words, _), (following, _) in zip(tasks, tasks[1:]):
        offset += -(-4 * len(words) // 64) * 64
        words[7] = offset  # where the next task starts, and its size
        words[1] = len(following) - 1 << 16
    return Program(target, tasks)


def small_program(target: str, pairs: list[tuple[int | None, int | None]], masked: bool = False) -> Program:
    """One small task for each (KernelCfg, MacCfg). The next register is all ones: it must never move.
    `masked`: one record with a mask, not one record for each register."""
    tasks = []
    for pair in pairs:
        registers = [(KERNEL_CFG[target] + 4 * slot, value) for slot, value in enumerate((*pair, 0xFFFFFFFF))
                     if value is not None]
        tasks.append([mask_record(registers)] if masked else [run_record(target, *register) for register in registers])
    return assemble(target, tasks)


def ask(program_settings: list[tuple[Program, int | None]]) -> list[tuple[list[int | None] | str, bytes | None]]:
    """For each (program, B): (B of each task, the stream after the set). With None for B nothing is set.
    A refusal gives its reason in place of the list."""
    lines = []
    for program, bits in program_settings:
        fields = [int(program.target[1:]), len(program.tasks), program.first, program.stream.hex()]
        lines.append(" ".join(map(str, ["get", *fields] if bits is None else ["set", *fields, bits])))
    answers = subprocess.run([str(DRIVER)], input="\n".join(lines) + "\n", capture_output=True, text=True,
                             check=True).stdout.splitlines()
    out = []
    for (_, bits), answer in zip(program_settings, answers, strict=True):
        text, stream = (answer, None) if bits is None else answer.rsplit(" ", 1)
        points = text if text.startswith("refused") else [None if item == "-" else int(item) for item in text.split()]
        out.append((points, None if stream is None else bytes.fromhex(stream)))
    return out


@functools.lru_cache(maxsize=None)
def corpus(target: str) -> dict[str, Program]:
    base, programs = ROOT / "research/oracles" / target, {}
    for path in sorted(base.rglob("*.json")):
        document = json.loads(path.read_text())
        if document.get("task_descriptors"):
            programs[path.relative_to(base).as_posix()] = oracle_program(target, document)
    return programs


class Corpus(unittest.TestCase):
    """Every program of the oracle corpus."""

    def answers(self, target: str, bits: int | None):
        programs = corpus(target)
        return zip(programs, programs.values(), ask([(program, bits) for program in programs.values()]), strict=True)

    def test_every_fp16_task_reads_16_and_no_other_task_reads_anything(self):
        for target in TARGETS:
            fp16 = 0
            for name, program, (points, _) in self.answers(target, None):
                want = [16 if is_fp16(kernel, mac) else None for kernel, mac, _ in program.tasks]
                self.assertEqual(points, want, f"{target} {name}")
                fp16 += want.count(16)
            self.assertGreater(fp16, 100, target)

    def test_a_set_moves_the_field_of_the_fp16_tasks_and_no_other_bit_of_the_stream(self):
        for target in TARGETS:
            for bits in (4, 20, 31):
                for name, program, (points, stream) in self.answers(target, bits):
                    fp16 = [is_fp16(kernel, mac) for kernel, mac, _ in program.tasks]
                    self.assertEqual(points, [bits if uses else None for uses in fp16], f"{target} {name}")
                    want = program.after([with_setting(mac, target, bits) if uses else None
                                          for uses, (_, mac, _) in zip(fp16, program.tasks)])
                    self.assertTrue(stream == want, f"{target} {name} B={bits}")  # the streams are too long to print

    def test_setting_the_default_changes_nothing(self):
        for target in TARGETS:
            for name, program, (_, stream) in self.answers(target, 16):
                self.assertTrue(stream == program.stream, f"{target} {name}")


def compiles(case: str, target: str):
    """A graph of the sweep: (KernelCfg, MacCfg) of its tasks without the attribute, and {B: MacCfg of each task}."""
    record = SWEEP[case][target]
    return ([(number(kernel), number(mac)) for kernel, mac in record["tasks"]],
            {int(bits): [number(word) for word in words] for bits, words in record["sweep"].items() if words})


class Sweep(unittest.TestCase):
    """Every graph of the sweep, at every B it was compiled with, for every target."""

    def test_a_set_gives_the_words_apple_wrote(self):
        for case in SWEEP:
            for target in TARGETS:
                tasks, words_at = compiles(case, target)
                self.assertTrue(words_at and set(words_at) <= set(SETTINGS))
                for masked in (False,) if target == "h13" else (False, True):
                    program = small_program(target, tasks, masked)
                    for (bits, words), (points, stream) in zip(words_at.items(), ask([(program, bits) for bits in words_at])):
                        where = f"{case} {target} B={bits} masked={masked}"
                        self.assertEqual(points, [bits if is_fp16(*task) else None for task in tasks], where)
                        # A set keeps the size of the stream: the word Apple leaves out at B = 20 stays, as its reset value.
                        want = program.after([None if mac is None else RESET if word is None else word
                                              for (_, mac), word in zip(tasks, words, strict=True)])
                        self.assertTrue(stream == want, where)

    def test_apples_own_words_read_as_the_setting_of_the_compile(self):
        not_shown = 0
        for case in SWEEP:
            for target in TARGETS:
                tasks, words_at = compiles(case, target)
                programs = [small_program(target, [(kernel, word) for (kernel, _), word in zip(tasks, words, strict=True)])
                            for words in words_at.values()]
                for bits, (points, _) in zip(words_at, ask([(program, None) for program in programs]), strict=True):
                    want = [bits if is_fp16(*task) else None for task in tasks]
                    for index, (kernel, _) in enumerate(tasks):
                        if want[index] == 20 and kernel is None:  # a zero field, and no word says that the kernel is fp16
                            want[index], not_shown = None, not_shown + 1
                    self.assertEqual(points, want, f"{case} {target} B={bits}")
        self.assertEqual(not_shown, 38)

    def test_an_int8_kernel_has_no_binary_point_at_any_setting(self):
        for target in TARGETS:
            tasks, words_at = compiles("conv_k1_int8", target)
            ((kernel, mac),) = tasks
            self.assertEqual(kernel & 3, INT8, target)
            self.assertEqual({word for words in words_at.values() for word in words}, {mac}, target)  # Apple's compiler
            program = small_program(target, tasks)
            for points, stream in ask([(program, bits) for bits in SETTINGS]):
                self.assertEqual(points, [None], target)
                self.assertTrue(stream == program.stream, target)

    def test_fp16_int8_and_pe_tasks_of_one_program_are_told_apart(self):
        """The words of a matmul, an int8 convolution and an add, side by side in one stream."""
        for target in TARGETS:
            fp16, int8 = compiles("mm_rt_64", target)[0][1], compiles("conv_k1_int8", target)[0][0]
            add = compiles("binary_add_1x64x8x8", target)[0][0]
            mixed = (int8[0], fp16[1])  # not from a compile: KernelCfg decides, also beside a field that is not 0
            program = small_program(target, [int8, fp16, add, fp16, mixed, int8])
            for bits, (points, stream) in zip(SETTINGS, ask([(program, bits) for bits in SETTINGS]), strict=True):
                self.assertEqual(points, [None, bits, None, bits, None, None], f"{target} B={bits}")
                word = with_setting(fp16[1], target, bits)
                self.assertTrue(stream == program.after([None, word, None, word, None, None]), f"{target} B={bits}")

    def test_all_parts_of_a_long_reduction_take_the_setting(self):
        """H13 splits K = 640 over tasks and adds their sums. Each task has its own MacCfg."""
        tasks, words_at = compiles("mm_rt_640", "h13")
        self.assertEqual([is_fp16(*task) for task in tasks], [True] * 6)
        for bits, (points, _) in zip(words_at, ask([(small_program("h13", tasks), bits) for bits in words_at]), strict=True):
            self.assertEqual(points, [bits] * 6)
            self.assertEqual({word & 0x1F00 for word in words_at[bits]}, {(bits - 20) * 256 & 0x1F00})


class Limits(unittest.TestCase):
    """Shapes the stream format allows and no program of the corpus has."""

    def check(self, program: Program, uses: list[bool], where: str) -> None:
        """Only the tasks of `uses` have a binary point, and a set moves only their MacCfg."""
        for bits in (4, 31):
            ((before, _), (after, stream)) = ask([(program, None), (program, bits)])
            self.assertEqual(before, [16 if use else None for use in uses], where)
            self.assertEqual(after, [bits if use else None for use in uses], where)
            want = program.after([with_setting(mac, program.target, bits) if use else None
                                  for use, (_, mac, _) in zip(uses, program.tasks, strict=True)])
            self.assertTrue(stream == want, where)

    def test_the_two_words_can_be_the_last_of_the_longest_record(self):
        for target in TARGETS:
            mac, base = with_setting(0xFFFFFFFF, target, 16), KERNEL_CFG[target]
            for size in (2, 3, 33, 64):  # a record holds up to 64 registers
                record = run_record(target, base + 8 - 4 * size, *[0xFFFFFFFF] * (size - 2), 0x82, mac)
                self.check(assemble(target, [[record], [record]]), [True, True], f"{target} run of {size}")
            if target != "h13":  # bits 14 and 15 of the mask
                record = mask_record([(base + 4 - 64, 0xFFFFFFFF), (base, 0x82), (base + 4, mac)])
                self.check(assemble(target, [[record], [record]]), [True, True], f"{target} mask")

    def test_a_task_can_have_the_most_words_its_size_field_holds(self):
        for target in TARGETS:
            pair = run_record(target, KERNEL_CFG[target], 0x82, with_setting(RESET, target, 16))
            free = (512 if target == "h13" else 2047) - HEADER_WORDS[target] - len(pair)
            filler = []
            while free:
                size = min(65, free if free != 66 else 64)  # a record is at least two words
                filler.append(run_record(target, 0x40, *[0xFFFFFFFF] * (size - 1)))
                free -= size
            large = [*filler, pair]
            self.check(assemble(target, [[pair], large, [pair]]), [True] * 3, target)

    def test_an_h13_address_counts_with_all_its_26_bits(self):
        pair = (0x82, with_setting(RESET, "h13", 16))
        far = run_record("h13", 0x02000000 | KERNEL_CFG["h13"], *pair)
        self.check(assemble("h13", [[far], [run_record("h13", KERNEL_CFG["h13"], *pair), far]]), [False, True], "h13")


class Refusals(unittest.TestCase):
    def test_an_h13_link_into_the_task_itself_is_refused(self):
        program = small_program("h13", [(0x82, 0x00101C00), (0x82, 0x00101C00)])
        stream = bytearray(program.stream)
        struct.pack_into("<I", stream, 28, program.first - 4)
        program.stream = bytes(stream)
        for points, after in ask([(program, None), (program, 8)]):
            self.assertEqual(points, "refused: binary point: task 0 links backwards")
            self.assertIn(after, (None, program.stream))
    def test_kernel_format_3_is_not_fp16(self):
        """No program of the corpus or the sweep has it. Bit 1 alone must not make it fp16."""
        for target in TARGETS:
            ((points, _),) = ask([(small_program(target, [(0x83, with_setting(RESET, target, 16))]), None)])
            self.assertEqual(points, [None], target)

    def test_a_set_needs_the_word_in_the_stream(self):
        """Apple leaves MacCfg out of an fp16 task at B = 20. It reads as 20, and there is no word to change."""
        for target in TARGETS[1:]:
            program = small_program(target, [(0x82, with_setting(RESET, target, 16)), (0x82, None)])
            ((before, _), (after, stream)) = ask([(program, None), (program, 8)])
            self.assertEqual(before, [16, 20], target)
            self.assertEqual(after, "refused: binary point: task 1 leaves MacCfg out", target)
            self.assertTrue(stream == program.stream, target)  # not even the task before it

    def test_a_stream_with_another_number_of_tasks_is_refused(self):
        for target in TARGETS[1:]:  # an H13 program is told how many links to follow
            for tasks in (1, 3):
                program = small_program(target, [(0x82, with_setting(RESET, target, 16))] * 2)
                program.tasks = program.tasks[:1] * tasks
                ((points, _),) = ask([(program, None)])
                self.assertEqual(points, f"refused: binary point: stream holds 2 tasks, not {tasks}", target)

    def test_a_setting_out_of_range_leaves_the_stream_alone(self):
        for target in TARGETS:
            program = small_program(target, [(0x82, with_setting(RESET, target, 16)), (0x81, RESET)])
            for bits in (-1, 3, 32):
                ((points, stream),) = ask([(program, bits)])
                self.assertEqual(points, f"refused: binary point: {bits} is outside 4 to 31", target)
                self.assertTrue(stream == program.stream, target)

    def test_a_record_that_leaves_its_task_is_refused_although_the_stream_goes_on(self):
        for target in TARGETS:
            program = small_program(target, [(0x82, RESET), (0x82, RESET)])
            start, words = (0, program.first // 4) if target == "h13" else (16, program.stream[18])
            stream, last = bytearray(program.stream), start + 4 * (words - 2)  # the last record of task 0 has one value
            (header,) = struct.unpack_from("<I", stream, last)
            struct.pack_into("<I", stream, last, header + (1 << 26 if target == "h13" else 1 << 15))  # and now two
            program.stream = bytes(stream)
            for points, after in ask([(program, None), (program, 8)]):
                self.assertEqual(points, "refused: binary point: task 0 has a truncated record", target)
                self.assertIn(after, (None, program.stream), target)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        DRIVER = Path(sys.argv.pop(1)).resolve()
    if not DRIVER.is_file():
        sys.exit(f"{DRIVER} is missing: run make test-binary-point-streams")
    unittest.main()

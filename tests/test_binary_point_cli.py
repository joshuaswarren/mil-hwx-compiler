#!/usr/bin/env python3
"""ANEBinaryPoint end to end: our task words against Apple's, for every value.

tests/fixtures/binary_point_sweep.json holds the NE words Apple's compiler wrote
with and without the attribute. This test compiles the same MIL with mil-hwxc,
decodes the result with the independent decoder in research/, and compares.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

import mint_oracles as om  # noqa: E402
from h13_td import register_words, split_h13_tasks, split_h14_tasks, decode_task  # noqa: E402

TOOL = ROOT / "build/mil-hwxc"
SWEEP = json.loads((ROOT / "tests/fixtures/binary_point_sweep.json").read_text())
MAC = {"h13": 0xC804, "h14": 0x0D04, "h15": 0x4904, "h16": 0x4904, "h17": 0x4904, "h18": 0x4904}
RESET = 0x00100000  # MacCfg after reset; Apple leaves the word out at this value
BUILD_INFO = "[buildInfo = dict<string, string>({})]"
CASE = "mm_const_256"  # the sweep graph every parity target of mil-hwxc lowers
WEIGHTS = om.blob(om.half_payload(256 * 256))


def with_program_point(mil: str, bits: object) -> str:
    assert mil.count(BUILD_INFO) == 1
    return mil.replace(BUILD_INFO, f"{BUILD_INFO[:-1]}, ANEBinaryPoint = {bits}]")


def pair(first: str = "", second: str = "", program: str = "") -> str:
    """Two matmuls in series, with optional extra attributes."""
    kind = om.tensor_type((1, 256))
    weight, _, _ = om.weight_constant("w", (256, 256))
    mil = om.program(f"{kind} x", [
        'bool f = const()[name = string("f"), val = bool(false)];',
        'bool t = const()[name = string("t"), val = bool(true)];', weight,
        f'{kind} a = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("a"){first}];',
        f'{kind} y = matmul(transpose_x = f, transpose_y = t, x = a, y = w)[name = string("y"){second}];',
    ], "y")
    return with_program_point(mil, program) if program else mil


def add(attribute: str = "") -> str:
    kind = om.tensor_type((1, 64, 1, 1))
    return om.program(f"{kind} x, {kind} z", [
        f'{kind} y = add(x = x, y = z)[name = string("y"){attribute}];'], "y")


def point(bits: int) -> str:
    return f", ANEBinaryPoint = int32({bits})"


class BinaryPoint(unittest.TestCase):
    def compile(self, mil: str, target: str, weights: bytes = WEIGHTS, schedule: str | None = None,
                ok: bool = True):
        """(manifest, program files, stderr) of one mil-hwxc run."""
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            (base / "model.mil").write_text(mil)
            (base / "weights.bin").write_bytes(weights)
            fmt = "anec" if target in ("H13", "H14") else "hwx"
            command = [str(TOOL), "--mil", str(base / "model.mil"), "--model-root", str(base),
                       "--output", str(base / "out"), "--target", target]
            if target not in ("H16G", "H18G"):
                command += ["--format", fmt]
            if target == "H18G":
                (base / "input").write_bytes(b"")
                command += ["--input", str(base / "input")]
            if schedule:
                command += ["--schedule", schedule]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if not ok:
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse((base / "out/manifest.json").exists())
                return None, [], result.stderr
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((base / "out/manifest.json").read_text())
            files = [(base / "out" / item["file"]).read_bytes() for item in manifest["programs"]]
            return manifest, files, result.stderr

    def words(self, data: bytes, target: str, count: int) -> list[int]:
        """MacCfg of each task, decoded by research/h13_td.py."""
        name = target.lower()
        if target in ("H13", "H14"):
            size, first, tasks = struct.unpack_from("<QII", data)
            self.assertEqual(tasks, count)
            stream_bytes, _ = struct.unpack_from("<QQ", data, 16)
            stream = data[0x1000:0x1000 + stream_bytes]
            if target == "H13":
                return self.linked(stream, first, count)
            decoded = [decode_task(task, name) for task in split_h14_tasks(stream)[:count]]
        else:
            decoded = om.parse_hwx(data, name)["task_descriptors"]
        self.assertEqual(len(decoded), count)
        return [register_words(task).get(MAC[name], RESET) for task in decoded]

    @staticmethod
    def points(manifest) -> list[set]:
        """The values in each program's tasks. H13 needs one task here, the others two."""
        return [set(item["taskBinaryPoints"]) for item in manifest["programs"]]

    def linked(self, stream: bytes, first: int, count: int) -> list[int]:
        words, offset, size = [], 0, first
        for _ in range(count):
            task = stream[offset:offset + size]
            words.append(register_words(decode_task(task, "h13")).get(MAC["h13"], RESET))
            header = struct.unpack_from("<10I", task)
            offset, size = header[7], (((header[1] >> 16) & 0x1FF) + 1) * 4
        return words

    def test_every_value_matches_apple(self):
        for target in ("H13", "H14", "H17", "H18"):
            apple = SWEEP["cases"][CASE][target.lower()]
            for bits, expected in apple["sweep"].items():
                with self.subTest(target=target, bits=bits):
                    mil = with_program_point(SWEEP["mil"][CASE], f"int32({bits})")
                    manifest, files, _ = self.compile(mil, target)
                    self.assertEqual(len(files), 1)
                    want = [RESET if word is None else int(word, 16) for word in expected]
                    if target == "H13":  # one task here: Apple's second, which does the matmul
                        want = want[1:]
                    got = self.words(files[0], target, len(want))
                    self.assertEqual([hex(word) for word in got], [hex(word) for word in want])
                    self.assertEqual(manifest["programs"][0]["taskBinaryPoints"], [int(bits)] * len(want))

    def test_only_the_field_changes(self):
        for target in ("H13", "H14", "H17", "H18"):
            with self.subTest(target=target):
                base, plain, _ = self.compile(SWEEP["mil"][CASE], target)
                self.assertNotIn("taskBinaryPoints", base["programs"][0])
                same = with_program_point(SWEEP["mil"][CASE], "int32(16)")
                self.assertEqual(self.compile(same, target)[1], plain)
                other = with_program_point(SWEEP["mil"][CASE], "int32(6)")
                changed = self.compile(other, target)[1]
                self.assertEqual(len(changed[0]), len(plain[0]))
                # One byte per task, as in Apple's own output.
                self.assertEqual(sum(a != b for a, b in zip(plain[0], changed[0])),
                                 base["programs"][0]["taskDescriptors"])

    def test_operations_carry_their_own_value(self):
        for target in ("H13", "H14", "H17", "H18"):
            with self.subTest(target=target):
                manifest, files, _ = self.compile(pair(point(8), point(24)), target)
                self.assertEqual(self.points(manifest), [{8}, {24}])
                self.assertNotEqual(*files)
                # An operation's value wins over the program's; the rest follow the program.
                manifest, _, _ = self.compile(pair(second=point(24), program="int32(10)"), target)
                self.assertEqual(self.points(manifest), [{10}, {24}])
                # An operation without one keeps the compiler default.
                manifest, mixed, _ = self.compile(pair(first=point(8)), target)
                self.assertNotIn("taskBinaryPoints", manifest["programs"][1])
                self.assertEqual(mixed[1], self.compile(pair(), target)[1][1])

    def test_invalid_values_are_rejected(self):
        for value in ("int32(3)", "int32(32)", "int32(-1)", "int32(0)", "fp16(8.0)", "8",
                      'string("8")', "bool(true)"):
            with self.subTest(value=value):
                _, _, stderr = self.compile(
                    with_program_point(SWEEP["mil"][CASE], value), "H13", ok=False)
                self.assertIn("mil.binary-point.invalid", stderr)
                _, _, stderr = self.compile(pair(f", ANEBinaryPoint = {value}"), "H14", ok=False)
                self.assertIn("mil.binary-point.invalid", stderr)

    def test_a_value_that_reaches_no_task_is_an_error(self):
        # Apple's compiler accepts the attribute on an operation and ignores it.
        for target in ("H13", "H14", "H17", "H18"):
            with self.subTest(target=target):
                _, _, stderr = self.compile(add(point(8)), target, ok=False)
                self.assertIn("mil.binary-point.not-applied", stderr)
                # On the program Apple drops it for a PE-only graph; so do we, with a warning.
                _, files, stderr = self.compile(with_program_point(add(), "int32(8)"), target)
                self.assertIn("warning [mil.binary-point.unused]", stderr)
                self.assertEqual(files, self.compile(add(), target)[1])

    def test_a_composed_chain_takes_one_value(self):
        kind = om.tensor_type((1, 256))
        relu = f'{kind} o = relu(x = product)[name = string("o")];'
        mil = SWEEP["mil"][CASE].replace("  } -> (product);", f"    {relu}\n  }} -> (o);")
        self.assertIn("relu", mil)
        for target in ("H13", "H14"):
            with self.subTest(target=target):
                chained = mil.replace('[name = string("product")]',
                                      f'[name = string("product"){point(12)}]')
                manifest, files, _ = self.compile(chained, target, schedule="chain")
                self.assertEqual(manifest["programs"][0]["taskBinaryPoints"], [12, 12])
                self.assertEqual(self.words(files[0], target, 2)[1] & 0x1F00, (12 - 20 & 31) << 8)
                mixed = chained.replace('[name = string("o")]', f'[name = string("o"){point(9)}]')
                _, _, stderr = self.compile(mixed, target, schedule="chain", ok=False)
                self.assertIn("mil.binary-point.mixed-composition", stderr)

    def test_targets_without_support_refuse(self):
        mil = with_program_point(SWEEP["mil"][CASE], "int32(8)")
        for target in ("H16G", "H18G"):
            with self.subTest(target=target):
                _, _, stderr = self.compile(mil, target, ok=False)
                self.assertIn("mil.binary-point.unsupported-target", stderr)


class Sweep(unittest.TestCase):
    """What the recorded compiler output says, independent of our compiler."""

    def test_field_is_the_value_less_20_in_twos_complement(self):
        checked = 0
        for case, targets in SWEEP["cases"].items():
            for target, record in targets.items():
                mask = 0x1F00 if target in ("h13", "h14", "h15") else 0x3F00
                for bits, words in record["sweep"].items():
                    if words is None:
                        self.assertFalse(4 <= int(bits) <= 31, (case, target, bits))
                        continue
                    for (kernel, base), word in zip(record["tasks"], words, strict=True):
                        old = RESET if base is None else int(base, 16)
                        new = RESET if word is None else int(word, 16)
                        uses = (int(kernel, 16) & 3 == 2 if kernel else bool(old & mask))
                        want = old & ~mask | (int(bits) - 20 << 8) & mask if uses else old
                        self.assertEqual(hex(new), hex(want), (case, target, bits))
                        checked += 1
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    if not TOOL.is_file():
        sys.exit(f"build {TOOL} first")
    unittest.main()

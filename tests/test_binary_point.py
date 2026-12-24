#!/usr/bin/env python3
"""Host tests for MacCfg's BinaryPoint field: where the sweeps put it, encoding and decoding, and what
the oracle corpus reads. Needs no compiler and no device."""

import collections
import contextlib
import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

import td_bitfields as bits  # noqa: E402

NARROW = ("h13", "h14", "h15")
OMITTED = 0x00100000  # the word H14 to H18 leave out


def sweep(target):
    """{(case, task index): {B: word}} of a target's sweep."""
    tasks = collections.defaultdict(dict)
    for sample in bits.load_sweep(bits.SWEEPS / f"{target}-maccfg-binary-point.json")["samples"]:
        tasks[sample["case"], sample["task"]][sample["knobs"]["ANEBinaryPoint"]] = int(sample["word"], 16)
    return tasks


class Sweeps(unittest.TestCase):
    def test_every_sweep_fits_one_position_and_the_pinned_width_is_the_narrowest(self):
        for target in bits.TARGETS:
            samples = bits.field_samples(bits.load_sweep(bits.SWEEPS / f"{target}-maccfg-binary-point.json"))
            (fit,) = bits.fitting_ranges(samples["BinaryPoint"])
            field = bits.binary_point_field(target)
            self.assertEqual((fit.lsb, fit.min_width), (8, 5 if target in NARROW else 6), target)
            self.assertEqual((field.lsb, field.width), (fit.lsb, fit.min_width), target)

    def test_every_setting_was_compiled_for_every_target(self):
        for target in bits.TARGETS:
            self.assertEqual({b for words in sweep(target).values() for b in words}, set(bits.BINARY_POINTS), target)

    def test_encoding_one_word_of_a_task_gives_every_other_word_the_compiler_wrote(self):
        for target in bits.TARGETS:
            for (case, task), words in sweep(target).items():
                start = words[4]
                for b, word in words.items():
                    self.assertEqual(bits.with_binary_point(start, target, b), word, f"{target} {case}#t{task} B={b}")
                    self.assertEqual(bits.binary_point(word, target), b)

    def test_h14_to_h18_leave_out_exactly_one_word(self):
        """A task has no sample at B = 20 when, and only when, its word would be 0x00100000. Another task of the
        same compile has one, so the compile did not fail. H13 writes the word."""
        for target in bits.TARGETS:
            tasks = sweep(target)
            without = {key for key, words in tasks.items() if 20 not in words}
            would_be_omitted = {key for key, words in tasks.items()
                                if bits.with_binary_point(words[4], target, 20) == OMITTED}
            self.assertTrue(would_be_omitted, target)
            self.assertEqual(without, set() if target == "h13" else would_be_omitted, target)
            self.assertIn(20, tasks["mm_const_256", 0])


class Encoding(unittest.TestCase):
    def test_every_setting_survives_a_round_trip_and_moves_no_other_bit(self):
        for target in bits.TARGETS:
            mask = bits.binary_point_field(target).mask
            for word in (0, 0xFFFFFFFF, 0x00101C00, 0x0012000C, 0x08100000):
                for b in bits.BINARY_POINTS:
                    encoded = bits.with_binary_point(word, target, b)
                    self.assertEqual(bits.binary_point(encoded, target), b)
                    self.assertEqual(encoded & ~mask, word & ~mask)

    def test_the_sign_changes_between_19_and_20(self):
        for target, low, minus_one in (("h13", 0x1000, 0x1F00), ("h18", 0x3000, 0x3F00)):
            self.assertEqual([bits.with_binary_point(0, target, b) for b in (4, 19, 20, 31)],
                             [low, minus_one, 0, 0x0B00])

    def test_a_setting_the_compiler_does_not_accept_is_refused(self):
        for b in (-1, 0, 3, 32, 63, 16.0, True, None):
            with self.assertRaisesRegex(ValueError, "not a setting"):
                bits.with_binary_point(0x00101C00, "h13", b)
        for word in (-1, 1 << 32):
            with self.assertRaisesRegex(ValueError, "32-bit"):
                bits.with_binary_point(word, "h13", 16)
            with self.assertRaisesRegex(ValueError, "32-bit"):
                bits.binary_point(word, "h13")

    def test_a_field_refuses_a_value_wider_than_itself(self):
        field = bits.Field("F", 8, 5, "x")
        self.assertEqual(field.insert(0xFFFFFFFF, 0), 0xFFFFE0FF)
        for value in (-1, 32):
            with self.assertRaisesRegex(ValueError, "does not fit in 5 bits"):
                field.insert(0, value)

    def test_a_word_of_another_target_is_refused_below_20_only(self):
        """The extra bit of H16 is the sign. From 20 up it is 0 and the two layouts agree."""
        for b in bits.BINARY_POINTS:
            word = bits.with_binary_point(OMITTED, "h15", b)
            if b < 20:
                with self.assertRaisesRegex(ValueError, "another target"):
                    bits.binary_point(word, "h16")
            else:
                self.assertEqual(bits.binary_point(word, "h16"), b)
        # the other way round the sign bit is outside the field, so nothing can notice
        self.assertEqual(bits.binary_point(0x00103C00, "h15"), 16)

    def test_bits_10_to_13_cannot_tell_four_settings_apart(self):
        """The range Workbook #334 first asked about starts two bits above the field."""
        words = [bits.with_binary_point(OMITTED, "h13", b) for b in (16, 17, 18, 19)]
        self.assertEqual({word >> 10 & 0xF for word in words}, {7})
        self.assertEqual([bits.binary_point(word, "h13") for word in words], [16, 17, 18, 19])

    def test_the_decode_command_prints_the_fractional_bits(self):
        def run(target, word):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return bits.main(["decode", target, word]), out.getvalue(), err.getvalue()

        self.assertEqual(run("h14", "0x00121c0c"),
                         (0, "BinaryPoint = 28\nfractional bits = 16\nbits no pinned field claims: 0x0012000c\n", ""))
        status, _, err = run("h16", "0x00101c00")
        self.assertEqual(status, 1)
        self.assertIn("another target", err)


class Corpus(unittest.TestCase):
    def test_the_compiler_writes_16_unless_h13_has_kernel_cfg_bit_1_clear(self):
        for target in bits.TARGETS:
            settings = set()
            for path in (bits.ORACLES / target).rglob("*.json"):
                for task in bits.json.loads(path.read_text()).get("task_descriptors") or []:
                    for base, block in task["blocks"].items():
                        if block.get("name") != "ne":
                            continue
                        words = {int(key, 16) - int(base, 16): int(value, 16) for key, value in block["words"].items()}
                        if 4 in words:
                            settings.add((bits.binary_point(words[4], target), words[0] >> 1 & 1 if 0 in words else None))
            self.assertEqual(settings, {(16, 1), (20, 0)} if target == "h13" else {(16, 1), (16, None)}, target)

    def test_h14_to_h18_never_write_the_word_they_leave_out(self):
        for target in bits.TARGETS:
            words = {word for _, _, _, word in bits.corpus(target, "MacCfg")}
            self.assertEqual(OMITTED in words, target == "h13", target)


if __name__ == "__main__":
    unittest.main()

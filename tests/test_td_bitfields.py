#!/usr/bin/env python3
"""Host tests for research/td_bitfields.py: field tables, the bit-range search, sweep fixtures,
and the MacCfg report against the checked-in oracle corpus. Needs no compiler and no device."""

import contextlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("td_bitfields", ROOT / "research" / "td_bitfields.py")
bits = importlib.util.module_from_spec(spec)
sys.modules["td_bitfields"] = bits
spec.loader.exec_module(bits)

Field = bits.Field


def planted(rng, lsb, width, count):
    """Words with a random value in bits lsb..lsb+width-1 and random bits everywhere else."""
    samples = []
    for value in [0, (1 << width) - 1] + [rng.randrange(1 << width) for _ in range(count)]:
        noise = rng.getrandbits(32) & ~(((1 << width) - 1) << lsb)
        samples.append((noise | value << lsb, value))
    return samples


class FieldTables(unittest.TestCase):
    def test_a_field_reads_its_own_bits(self):
        field = Field("F", 8, 5, "x.json")
        self.assertEqual(field.mask, 0x1F00)
        self.assertEqual(field.extract(0x00101C00), 0x1C)
        self.assertEqual(field.extract(0xFFFFE0FF), 0)

    def test_decode_returns_the_bits_no_field_claims(self):
        values, rest = bits.decode(0x00121C0C, [Field("Low", 0, 5, "x"), Field("Mid", 16, 2, "x")])
        self.assertEqual(values, {"Low": 0x0C, "Mid": 2})
        self.assertEqual(rest, 0x00101C00)
        self.assertEqual(bits.decode(0xDEADBEEF, []), ({}, 0xDEADBEEF))
        self.assertEqual(bits.decode(0xFFFFFFFF, [Field("Top", 31, 1, "x")]), ({"Top": 1}, 0x7FFFFFFF))
        for word in (1 << 32, -1):
            with self.assertRaises(ValueError, msg=word):
                bits.decode(word, [])

    def test_a_table_is_refused_when_fields_overlap_repeat_or_leave_the_word(self):
        for fields in ([Field("A", 0, 4, "x"), Field("B", 3, 2, "x")],
                       [Field("A", 0, 4, "x"), Field("A", 8, 2, "x")],
                       [Field("A", 30, 3, "x")],
                       [Field("A", -1, 2, "x")],
                       [Field("A", 4, 0, "x")]):
            with self.assertRaises(ValueError, msg=fields):
                bits.check_table(fields)
        bits.check_table([Field("A", 0, 4, "x"), Field("B", 4, 28, "x")])

    def test_the_shipped_tables_are_valid_and_cover_every_target(self):
        for register, by_target in bits.PINNED.items():
            self.assertIn(register, bits.REGISTERS)
            self.assertEqual(tuple(by_target), bits.TARGETS)
            for target, fields in by_target.items():
                bits.check_table(fields)
                for field in fields:
                    self.assertTrue((bits.ROOT / field.evidence).is_file(), f"{target} {field.name}: {field.evidence}")


class FittingRanges(unittest.TestCase):
    def test_a_planted_field_is_found_at_its_position_and_nowhere_else(self):
        rng = random.Random(334)
        for _ in range(300):
            width = rng.randrange(1, 9)
            lsb = rng.randrange(0, 33 - width)
            fits = bits.fitting_ranges(planted(rng, lsb, width, 40))
            self.assertEqual([(fit.lsb, fit.min_width) for fit in fits], [(lsb, width)], (lsb, width))
            # random bits above the field end it there, unless it reaches the top of the word
            self.assertEqual(fits[0].max_width, width, (lsb, width))

    def test_zero_bits_above_a_field_widen_what_fits(self):
        samples = [(0x00000100 | value << 2, value) for value in range(8)]  # bits 2-4, bit 8 set, 5-7 clear
        self.assertEqual(bits.fitting_ranges(samples), [bits.Fit(2, 3, 6)])

    def test_too_few_samples_leave_several_positions(self):
        # two words that differ in bits 4 and 12 alike: either could be the one-bit field
        self.assertEqual([fit.lsb for fit in bits.fitting_ranges([(0x0000, 0), (0x1010, 1)])], [4, 12])

    def test_samples_that_contradict_each_other_fit_nowhere(self):
        self.assertEqual(bits.fitting_ranges([(0x10, 1), (0x10, 0), (0x00, 1)]), [])

    def test_one_expected_value_pins_nothing(self):
        with self.assertRaisesRegex(ValueError, "one value"):
            bits.fitting_ranges([(0x00101C00, 7), (0x00121C0C, 7)])
        with self.assertRaisesRegex(ValueError, "one value"):
            bits.fitting_ranges([])

    def test_a_word_wider_than_32_bits_or_a_negative_reading_is_refused(self):
        for samples in ([(1 << 32, 0), (0, 1)], [(0, -1), (0, 1)]):
            with self.assertRaises(ValueError):
                bits.fitting_ranges(samples)


def sweep(**changes):
    doc = {"schema": 1, "target": "h13", "register": "MacCfg", "source": {"host": "test"},
           "samples": [{"case": "a", "task": 0, "word": "0x00000300", "expected": {"F": 3}},
                       {"case": "b", "task": 1, "word": "0x00000100", "expected": {"F": 1}, "knobs": {"scale": 2}}]}
    doc.update(changes)
    return doc


class SweepFixtures(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sweep.json"

    def load(self, doc):
        self.path.write_text(json.dumps(doc))
        return bits.load_sweep(self.path)

    def test_a_well_formed_sweep_loads_and_gives_samples_per_field(self):
        doc = self.load(sweep())
        self.assertEqual(bits.field_samples(doc), {"F": [(0x300, 3), (0x100, 1)]})
        self.assertEqual(bits.check_sweep(doc), [])

    def test_each_format_error_is_refused_with_the_file_and_the_sample(self):
        sample = sweep()["samples"][0]
        cases = {
            "schema": sweep(schema=2),
            "schema must": sweep(schema=True),
            "schema must be": sweep(schema=1.0),
            "target": sweep(target="h12"),
            "register": sweep(register="KernelCfg"),
            "source": sweep(source={}),
            "samples": sweep(samples=[]),
            "sample 0: case": sweep(samples=[{**sample, "case": ""}]),
            "sample 0: task": sweep(samples=[{**sample, "task": True}]),
            "sample 0: word must": sweep(samples=[{**sample, "word": "768"}]),
            "sample 0: word must be": sweep(samples=[{**sample, "word": "0xzz"}]),
            "sample 0: word must be a": sweep(samples=[{**sample, "word": "0x1_0"}]),
            "sample 0: word must be a hex": sweep(samples=[{**sample, "word": "0x+1"}]),
            "sample 0: word is not 32 bits": sweep(samples=[{**sample, "word": "0x100000000"}]),
            "sample 0: expected must": sweep(samples=[{**sample, "expected": {}}]),
            "sample 0: expected F": sweep(samples=[{**sample, "expected": {"F": 1.5}}]),
            "sample 0: expected F must": sweep(samples=[{**sample, "expected": {"F": 1 << 32}}]),
            "sample 0: expected F must be": sweep(samples=[{**sample, "expected": {"F": True}}]),
        }
        for message, doc in cases.items():
            with self.assertRaises(ValueError, msg=message) as raised:
                self.load(doc)
            self.assertIn(message, str(raised.exception))
            self.assertIn(str(self.path), str(raised.exception))

    def test_a_pinned_field_is_checked_against_every_sample(self):
        doc = self.load(sweep())
        right = {"MacCfg": {target: (Field("F", 8, 2, "x"),) for target in bits.TARGETS}}
        wrong = {"MacCfg": {target: (Field("F", 9, 2, "x"),) for target in bits.TARGETS}}
        self.assertEqual(bits.check_sweep(doc, right), [])
        problems = bits.check_sweep(doc, wrong)
        self.assertEqual(len(problems), 2)
        self.assertIn("a#t0: F at bits 9..10 reads 1 in 0x00000300, expected 3", problems)

    def test_an_unpinned_field_must_fit_somewhere_and_vary(self):
        nowhere = self.load(sweep(samples=[{"case": "a", "task": 0, "word": "0x10", "expected": {"F": 1}},
                                           {"case": "b", "task": 0, "word": "0x10", "expected": {"F": 0}},
                                           {"case": "c", "task": 0, "word": "0x00", "expected": {"F": 1}}]))
        self.assertEqual(bits.check_sweep(nowhere), ["F: no bit range reads the expected value in every sample"])
        constant = self.load(sweep(samples=[{"case": "a", "task": 0, "word": "0x10", "expected": {"F": 1}}]))
        self.assertIn("one value", bits.check_sweep(constant)[0])

    def test_the_pin_command_prints_the_position_and_fails_on_a_bad_file(self):
        self.load(sweep())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(bits.main(["pin", str(self.path)]), 0)
            self.path.write_text("{}")
            self.assertEqual(bits.main(["pin", str(self.path)]), 1)
        self.assertIn("F: lsb 8, msb 9 to 31", out.getvalue())  # nothing above bit 9 is set in the two words
        self.assertIn("schema must be 1", err.getvalue())

    def test_every_checked_in_sweep_loads_and_agrees_with_the_pinned_table(self):
        for path in sorted(bits.SWEEPS.glob("*.json")):
            self.assertEqual(bits.check_sweep(bits.load_sweep(path)), [], path.name)


class OracleCorpus(unittest.TestCase):
    def test_bit_classes_and_their_spelling(self):
        self.assertEqual(bits.bit_classes([0x00101C00, 0x00121C0C, 0x00100000]), (0x00100000, 0x00021C0C))
        self.assertEqual(bits.bit_classes([]), (0, 0))
        self.assertEqual(bits.bit_list(0x00021C0C), "2-3, 10-12, 17")
        self.assertEqual(bits.bit_list(0x80000001), "0, 31")
        self.assertEqual(bits.bit_list(0), "none")

    def test_mac_cfg_is_the_second_word_of_the_ne_block(self):
        doc = {"case": "c", "task_descriptors": [
            {"blocks": {"0x00500": {"name": "l2", "words": {"0x00504": "0x1"}},
                        "0x00d00": {"name": "ne", "words": {"0x00d00": "0x80", "0x00d04": "0x00101c00"}}}},
            {"blocks": {"0x00d00": {"name": "ne", "words": {"0x00d00": "0x80"}}}},
            {"blocks": {"0x00500": {"name": "l2", "words": {}}}},
        ]}
        self.assertEqual(bits.register_words(doc, "MacCfg"), [(0, 0x00D04, 0x00101C00), (1, 0x00D04, None)])
        self.assertEqual(bits.register_words({"case": "failed", "task_descriptors": None}, "MacCfg"), [])

    def test_every_target_has_one_mac_cfg_address_in_the_corpus(self):
        expected = {"h13": 0x0C804, "h14": 0x00D04, "h15": 0x04904, "h16": 0x04904, "h17": 0x04904, "h18": 0x04904}
        for target in bits.TARGETS:
            rows = bits.corpus(target, "MacCfg")
            self.assertTrue(rows, target)
            self.assertEqual({address for _, _, address, _ in rows}, {expected[target]}, target)

    def test_the_checked_in_report_is_current(self):
        self.assertEqual(bits.main(["report", "--check"]), 0)


if __name__ == "__main__":
    unittest.main()

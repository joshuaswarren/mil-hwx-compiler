#!/usr/bin/env python3
"""Bit fields of task-descriptor register words, and the fixtures that pin them.

A field of a register word (MacCfg's binary point, say) is pinned by compiles that differ in one
thing: each gives a word and the value the field should read. `fitting_ranges` lists every bit
range that reads the expected value in all of them, so the evidence decides the position and
nobody's memory of a register map does. A pinned field goes into PINNED with the fixture that
pins it, and every fixture is decoded against PINNED from then on.

    td_bitfields.py report [--check]     research/audits/mac-cfg-bits.md from research/oracles:
                                         MacCfg's words, what bits 10 to 13 go with, the 8-bit cases
    td_bitfields.py pin FIXTURE.json ... the bit ranges a sweep fixture allows, per field
    td_bitfields.py decode TARGET WORD   the pinned fields of one word, and the bits left over

Sweep fixture (research/bitfield_sweeps/README.md):

    {"schema": 1, "target": "h13", "register": "MacCfg", "source": {...},
     "samples": [{"case": "...", "task": 0, "word": "0x00101c00",
                  "expected": {"BinaryPoint": 7}, "knobs": {...}}]}
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
ORACLES = ROOT / "oracles"
SWEEPS = ROOT / "bitfield_sweeps"
REPORT = ROOT / "audits" / "mac-cfg-bits.md"
TARGETS = ("h13", "h14", "h15", "h16", "h17", "h18")
WORD_BITS = 32

# register -> (block name in the oracle JSON, byte offset of the word inside that block)
REGISTERS = {"MacCfg": ("ne", 4)}
# The first five words of the NE block, in address order (research/h14-oracle-analysis.py NE_NAMES).
NE_WORDS = ("KernelCfg", "MacCfg", "MatrixVectorBias", "AccBias", "PostScale")
# (lsb, width) of the MacCfg bits Workbook #334 asks about. In the corpus, 10 to 12 are set in every
# word of H14 to H18 and differ on H13, and 13 is set on H16 to H18 only. The report says what they go
# with. It does not say what they mean: that takes a sweep fixture.
WATCHED = (10, 4)


@dataclass(frozen=True)
class Field:
    name: str
    lsb: int
    width: int
    evidence: str  # the fixture that pins it, relative to research/

    @property
    def mask(self) -> int:
        return ((1 << self.width) - 1) << self.lsb

    def extract(self, word: int) -> int:
        return (word & self.mask) >> self.lsb

    def insert(self, word: int, value: int) -> int:
        """`word` with this field set to `value` and every other bit kept."""
        if not 0 <= word < 1 << WORD_BITS:
            raise ValueError(f"0x{word:x} is not a {WORD_BITS}-bit word")
        if not 0 <= value < 1 << self.width:
            raise ValueError(f"{self.name}: {value} does not fit in {self.width} bits")
        return word & ~self.mask | value << self.lsb


# register -> target -> its pinned fields. A field enters with a sweep fixture that fits one lsb only.
PINNED: dict[str, dict[str, tuple[Field, ...]]] = {"MacCfg": {
    target: (Field("BinaryPoint", 8, 5 if target in ("h13", "h14", "h15") else 6,
                   f"bitfield_sweeps/{target}-maccfg-binary-point.json"),)
    for target in TARGETS}}

# The BinaryPoint field holds the accumulator's fractional bits less this, in two's complement.
BINARY_POINT_BIAS = 20
BINARY_POINTS = range(4, 32)  # the settings the reference compiler accepts for ANEBinaryPoint


def binary_point_field(target: str) -> Field:
    return next(field for field in PINNED["MacCfg"][target] if field.name == "BinaryPoint")


def binary_point(word: int, target: str) -> int:
    """The fractional bits a MacCfg word asks for. Raises ValueError for a reading the compiler does
    not accept as a setting: most such words belong to another target."""
    field = binary_point_field(target)
    raw = decode(word, (field,))[0][field.name]
    bits = BINARY_POINT_BIAS + raw - (raw >> field.width - 1 << field.width)
    if bits not in BINARY_POINTS:
        raise ValueError(f"0x{word:08x} reads as {bits} fractional bits on {target}, which is not a setting "
                         f"({BINARY_POINTS[0]} to {BINARY_POINTS[-1]}); is it a word of another target?")
    return bits


def with_binary_point(word: int, target: str, bits: int) -> int:
    """`word` with its binary point set to `bits` fractional bits and every other bit kept."""
    if type(bits) is not int or bits not in BINARY_POINTS:
        raise ValueError(f"{bits!r} is not a setting ({BINARY_POINTS[0]} to {BINARY_POINTS[-1]} fractional bits)")
    field = binary_point_field(target)
    return field.insert(word, bits - BINARY_POINT_BIAS & (1 << field.width) - 1)


def check_table(fields: Iterable[Field]) -> None:
    """Raise ValueError unless the fields are named once each, inside the word, and disjoint."""
    claimed = 0
    names: set[str] = set()
    for field in fields:
        if field.width < 1 or field.lsb < 0 or field.lsb + field.width > WORD_BITS:
            raise ValueError(f"{field.name}: bits {field.lsb}..{field.lsb + field.width - 1} are not in a {WORD_BITS}-bit word")
        if field.name in names:
            raise ValueError(f"{field.name}: named twice")
        if claimed & field.mask:
            raise ValueError(f"{field.name}: overlaps another field")
        names.add(field.name)
        claimed |= field.mask


def decode(word: int, fields: Iterable[Field]) -> tuple[dict[str, int], int]:
    """The value of each field, and the bits of `word` that no field claims."""
    fields = tuple(fields)
    check_table(fields)
    if not 0 <= word < 1 << WORD_BITS:
        raise ValueError(f"0x{word:x} is not a {WORD_BITS}-bit word")
    rest = word
    for field in fields:
        rest &= ~field.mask
    return {field.name: field.extract(word) for field in fields}, rest


@dataclass(frozen=True)
class Fit:
    lsb: int
    min_width: int  # the widest expected value needs this many bits
    max_width: int  # one bit more and some sample reads a different value


def fitting_ranges(samples: Iterable[tuple[int, int]]) -> list[Fit]:
    """Every bit range that reads `expected` in each (word, expected) sample.

    Raises ValueError when the samples cannot tell a field from a constant: fewer than two
    different expected values."""
    samples = list(samples)
    if any(expected < 0 or not 0 <= word < 1 << WORD_BITS for word, expected in samples):
        raise ValueError("a word is not 32 bits, or an expected value is negative")
    if len({expected for _, expected in samples}) < 2:
        raise ValueError("the samples expect one value only; a field is pinned by words where it differs")
    need = max(expected.bit_length() for _, expected in samples)
    fits = []
    for lsb in range(WORD_BITS - need + 1):
        widest = WORD_BITS - lsb
        for word, expected in samples:
            wrong = (word >> lsb) ^ expected
            if wrong:  # a range fits this sample up to its lowest wrong bit
                widest = min(widest, (wrong & -wrong).bit_length() - 1)
        if widest >= need:
            fits.append(Fit(lsb, need, widest))
    return fits


def register_words(doc: dict[str, Any], register: str) -> list[tuple[int, int, int | None]]:
    """(task index, address, word) of `register` in each task descriptor that has its block.
    The word is None when the oracle JSON does not list that address."""
    block_name, offset = REGISTERS[register]
    found = []
    for index, task in enumerate(doc.get("task_descriptors") or []):
        for base, block in task["blocks"].items():
            if block.get("name") != block_name:
                continue
            address = int(base, 16) + offset
            words = {int(key, 16): int(value, 16) for key, value in block["words"].items()}
            found.append((index, address, words.get(address)))
    return found


def corpus(target: str, register: str, oracles: Path = ORACLES) -> list[tuple[str, int, int, int | None]]:
    """(case, task index, address, word) for every task descriptor of a target's oracle JSON."""
    rows = []
    for name, doc in documents(target, oracles):
        rows.extend((name, index, address, word) for index, address, word in register_words(doc, register))
    return rows


def documents(target: str, oracles: Path = ORACLES) -> Iterable[tuple[str, dict[str, Any]]]:
    """(name, document) for every oracle JSON of a target, subdirectories included (H13 keeps its
    batched, boolean and layout captures in three). The files directly in the target's directory come
    first, in file-name order, under their case name. A file in a subdirectory is named by its path
    there without `.json`, because its case name can repeat one from the directory above."""
    base = oracles / target
    for path in sorted(base.rglob("*.json"), key=lambda path: (path.parent != base, path)):
        doc = json.loads(path.read_text())
        yield (doc["case"] if path.parent == base else path.relative_to(base).with_suffix("").as_posix()), doc


def ne_rows(doc: dict[str, Any]) -> list[tuple[int, dict[str, int]]]:
    """(task index, {NE word name: value}) for each task descriptor that has an NE block.
    A word the oracle JSON does not list is left out: an absent write is not a zero write."""
    rows = []
    for index, task in enumerate(doc.get("task_descriptors") or []):
        for base, block in task["blocks"].items():
            if block.get("name") != "ne":
                continue
            words = {int(key, 16): int(value, 16) for key, value in block["words"].items()}
            rows.append((index, {name: words[int(base, 16) + 4 * slot]
                                 for slot, name in enumerate(NE_WORDS) if int(base, 16) + 4 * slot in words}))
    return rows


def single_bit_splits(rows: Iterable[dict[str, int]], lsb: int, width: int) -> list[tuple[str, int, int, int]]:
    """(word name, bit, value when clear, value when set) for every bit of another NE word that sorts
    the task descriptors by MacCfg bits lsb..lsb+width-1: every descriptor with the bit clear reads
    one value there, every descriptor with it set reads one other value.

    Descriptors that list no MacCfg are left out. A word that one of the others does not list splits
    nothing, because its bit is unknown there."""
    rows = [row for row in rows if "MacCfg" in row]
    mask = (1 << width) - 1
    splits = []
    for name in NE_WORDS:
        if name == "MacCfg" or any(name not in row for row in rows):
            continue
        for bit in range(WORD_BITS):
            seen: tuple[set[int], set[int]] = (set(), set())
            for row in rows:
                seen[row[name] >> bit & 1].add(row["MacCfg"] >> lsb & mask)
            if len(seen[0]) == 1 and len(seen[1]) == 1 and seen[0] != seen[1]:
                splits.append((name, bit, min(seen[0]), min(seen[1])))
    return splits


EIGHT_BIT_TENSOR = re.compile(r"tensor<u?int8\b")


def scale_values(mil: str) -> list[float]:
    """The values of the float constants that a `scale = name` argument in the MIL text names."""
    values = []
    for name in dict.fromkeys(re.findall(r"\bscale\s*=\s*(\w+)", mil)):
        for text in re.findall(rf"\b{name}\s*=\s*const\(\)\[[^\]]*?\bval\s*=\s*fp(?:16|32)\(([^)]+)\)", mil):
            values.append(float.fromhex(text) if "0x" in text.lower() else float(text))
    return values


def float_encodings(value: float) -> dict[int, str]:
    """{word: 'fp16' or 'fp32'} for the encodings of `value` that a 32-bit word can hold whole."""
    found = {}
    for code, label in (("<e", "fp16"), ("<f", "fp32")):
        try:
            raw = struct.pack(code, value)
        except (OverflowError, struct.error):
            continue
        found[int.from_bytes(raw, "little")] = label
    return found


def eight_bit_rows(doc: dict[str, Any]) -> list[tuple[int, list[str], int | None, list[str]]]:
    """For a case whose MIL declares an 8-bit tensor, one row per task descriptor:
    (task index, names of the blocks it writes, MacCfg or None, the words that are the fp16 or fp32
    encoding of a `scale` argument or of its reciprocal). Any other case gives no rows."""
    mil = doc.get("mil") or ""
    if not EIGHT_BIT_TENSOR.search(mil):
        return []
    wanted: dict[int, str] = {}
    for scale in scale_values(mil):
        for value, what in ((scale, "the scale"), (1 / scale if scale else None, "1 / scale")):
            if value is not None:
                for word, kind in float_encodings(value).items():
                    wanted.setdefault(word, f"{kind} {value:g}, {what}")
    mac_cfg = {index: word for index, _, word in register_words(doc, "MacCfg")}
    rows = []
    for index, task in enumerate(doc.get("task_descriptors") or []):
        hits = [f"`{address}` = `{value}` ({wanted[int(value, 16)]})"
                for block in task["blocks"].values() for address, value in sorted(block["words"].items())
                if int(value, 16) in wanted]
        rows.append((index, [block.get("name", "?") for block in task["blocks"].values()], mac_cfg.get(index), hits))
    return rows


def bit_classes(words: Iterable[int]) -> tuple[int, int]:
    """(bits set in every word, bits set in some word but not all)."""
    words = list(words)
    always, ever = (1 << WORD_BITS) - 1, 0
    for word in words:
        always &= word
        ever |= word
    return (always, ever & ~always) if words else (0, 0)


def bit_list(mask: int) -> str:
    """Set bits as ranges: 0x1c1f -> '0-4, 10-12'."""
    runs, bit = [], 0
    while bit < WORD_BITS:
        if mask >> bit & 1:
            end = bit
            while end + 1 < WORD_BITS and mask >> (end + 1) & 1:
                end += 1
            runs.append(str(bit) if end == bit else f"{bit}-{end}")
            bit = end
        bit += 1
    return ", ".join(runs) or "none"


def load_sweep(path: Path) -> dict[str, Any]:
    """A sweep fixture, checked. Raises ValueError naming the file and the sample."""
    def bad(what: str) -> ValueError:
        return ValueError(f"{path}: {what}")

    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or type(doc.get("schema")) is not int or doc["schema"] != 1:
        raise bad("schema must be 1")
    if doc.get("target") not in TARGETS:
        raise bad(f"target must be one of {', '.join(TARGETS)}")
    if doc.get("register") not in REGISTERS:
        raise bad(f"register must be one of {', '.join(REGISTERS)}")
    if not isinstance(doc.get("source"), dict) or not doc["source"]:
        raise bad("source must say where the compiles ran")
    samples = doc.get("samples")
    if not isinstance(samples, list) or not samples:
        raise bad("samples must be a non-empty list")
    for number, sample in enumerate(samples):
        where = f"sample {number}"
        if not isinstance(sample, dict) or not isinstance(sample.get("case"), str) or not sample["case"]:
            raise bad(f"{where}: case must be a name")
        if type(sample.get("task")) is not int or sample["task"] < 0:
            raise bad(f"{where}: task must be a task-descriptor index")
        word = sample.get("word")
        if not isinstance(word, str) or not re.fullmatch(r"0x[0-9a-fA-F]+", word):
            raise bad(f"{where}: word must be a hex string")
        if int(word, 16) >= 1 << WORD_BITS:
            raise bad(f"{where}: word is not 32 bits")
        expected = sample.get("expected")
        if not isinstance(expected, dict) or not expected:
            raise bad(f"{where}: expected must name at least one field")
        for name, reading in expected.items():
            if type(reading) is not int or not 0 <= reading < 1 << WORD_BITS:
                raise bad(f"{where}: expected {name} must be a non-negative integer that fits the word")
    return doc


def field_samples(sweep: dict[str, Any]) -> dict[str, list[tuple[int, int]]]:
    by_field: dict[str, list[tuple[int, int]]] = {}
    for sample in sweep["samples"]:
        for name, reading in sample["expected"].items():
            by_field.setdefault(name, []).append((int(sample["word"], 16), reading))
    return by_field


def check_sweep(sweep: dict[str, Any], pinned: dict[str, dict[str, tuple[Field, ...]]] = PINNED) -> list[str]:
    """What is wrong with a sweep that `load_sweep` returned: a sample a pinned field reads
    differently, or a field no bit range can read. An empty list means the sweep agrees with the
    table and with itself."""
    problems = []
    fields = {field.name: field for field in pinned[sweep["register"]][sweep["target"]]}
    for name, samples in sorted(field_samples(sweep).items()):
        if name in fields:
            field = fields[name]
            for sample in sweep["samples"]:
                if name in sample["expected"] and field.extract(int(sample["word"], 16)) != sample["expected"][name]:
                    problems.append(f"{sample['case']}#t{sample['task']}: {name} at bits {field.lsb}..{field.lsb + field.width - 1} "
                                    f"reads {field.extract(int(sample['word'], 16))} in {sample['word']}, expected {sample['expected'][name]}")
            continue
        try:
            if not fitting_ranges(samples):
                problems.append(f"{name}: no bit range reads the expected value in every sample")
        except ValueError as error:
            problems.append(f"{name}: {error}")
    return problems


def report(oracles: Path = ORACLES) -> str:
    lines = [
        "# MacCfg bits in the oracle corpus",
        "",
        "Generated by `python3 research/td_bitfields.py report` from `research/oracles`. Do not edit.",
        "",
        "MacCfg is the second word of the NE block. This lists what the checked-in oracle programs show",
        "of it: where it sits, which bits are the same in every task descriptor of a target, and which",
        "differ. It names no field. A field is pinned by a sweep fixture (`research/bitfield_sweeps`),",
        "not by this corpus: a bit that never differs here cannot be told from a constant.",
        "",
        "| Target | Address | Task descriptors with an NE block | Distinct words | Bits set in every word | Bits that differ |",
        "|---|---|---|---|---|---|",
    ]
    details = []
    lsb, width = WATCHED
    watched = f"{lsb} to {lsb + width - 1}"
    goes_with = [
        "", f"## What bits {watched} go with", "",
        f"The value of MacCfg bits {watched} in each target, and every bit of the other NE words",
        f"({', '.join(name for name in NE_WORDS if name != 'MacCfg')}) that sorts the task descriptors the same way:",
        "all descriptors with that bit clear read one value, all with it set read another. A bit listed",
        "here goes with the value in this corpus. Nothing here says one causes the other.",
        "",
        "| Target | Value: task descriptors | Bits that split the descriptors by that value |",
        "|---|---|---|",
    ]
    eight_bit = [
        "", "## Cases with an 8-bit tensor", "",
        "Every case whose MIL declares an `int8` or `uint8` tensor, one row per task descriptor. The last",
        "column lists the words that are the fp16 or fp32 encoding of a `scale` argument of the MIL, or of",
        "its reciprocal.",
        "",
        "| Target | Case | Task descriptor | Blocks written | MacCfg | Words equal to the scale or 1 / scale |",
        "|---|---|---|---|---|---|",
    ]
    eight_bit_cases = 0
    for target in TARGETS:
        rows, ne = [], []
        nested_files = nested_rows = repeated_files = repeated_rows = 0
        programs: set[str] = set()
        for name, doc in documents(target, oracles):
            mac_cfg = register_words(doc, "MacCfg")
            rows.extend((name, index, address, word) for index, address, word in mac_cfg)
            if "/" in name:
                nested_files += 1
                nested_rows += len(mac_cfg)
            digest = doc.get("hwx_sha256")
            if digest and mac_cfg:
                repeated_files += digest in programs
                repeated_rows += len(mac_cfg) if digest in programs else 0
                programs.add(digest)
            ne.extend(words for _, words in ne_rows(doc))
            found = eight_bit_rows(doc)
            eight_bit_cases += bool(found)
            eight_bit += [f"| {target} | {name} | {index} | {', '.join(blocks)} | "
                          f"{'not written' if word is None else f'`0x{word:08x}`'} | {'; '.join(hits) or 'none'} |"
                          for index, blocks, word, hits in found]
        values = Counter(words["MacCfg"] >> lsb & ((1 << width) - 1) for words in ne if "MacCfg" in words)
        splits = single_bit_splits(ne, lsb, width)
        goes_with.append(
            f"| {target} | {', '.join(f'{value}: {count}' for value, count in sorted(values.items(), key=lambda item: (-item[1], item[0])))} | "
            + ("; ".join(f"{name} bit {bit} (clear: {clear}, set: {is_set})" for name, bit, clear, is_set in splits)
               or ("one value, nothing to split" if len(values) < 2 else "none")) + " |")
        words = [word for _, _, _, word in rows if word is not None]
        addresses = sorted({address for _, _, address, _ in rows})
        always, differ = bit_classes(words)
        counts = Counter(words)
        lines.append(f"| {target} | {', '.join(f'`0x{address:05x}`' for address in addresses) or 'none'} | {len(rows)} | "
                     f"{len(counts)} | {bit_list(always)} | {bit_list(differ)} |")
        first: dict[int, str] = {}
        for case, index, _, word in rows:
            if word is not None:
                first.setdefault(word, f"{case}#t{index}")
        details += ["", f"## {target}", "", "| Word | Task descriptors | First case |", "|---|---|---|"]
        details += [f"| `0x{word:08x}` | {count} | {first[word]} |"
                    for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
        missing = sum(word is None for _, _, _, word in rows)
        if missing:
            details += ["", f"{missing} task descriptors have an NE block whose JSON does not list the word."]
        if nested_files:
            details += ["", f"{nested_rows} of the task descriptors are in the {nested_files} files of this target's subdirectories."]
        if repeated_files:
            details += ["", (f"{repeated_rows} task descriptors are counted twice: "
                             + ("1 program is" if repeated_files == 1 else f"{repeated_files} programs are")
                             + " in the corpus under a second file name with the same `hwx_sha256`.")]
    if not eight_bit_cases:
        eight_bit = eight_bit[:3] + ["None."]
    lines += details + goes_with + eight_bit + ["", "## Pinned fields", ""]
    pinned = [(target, field) for target in TARGETS for field in PINNED["MacCfg"][target]]
    if pinned:
        lines += ["| Target | Field | Bits | Evidence |", "|---|---|---|---|"]
        lines += [f"| {target} | {field.name} | {field.lsb}-{field.lsb + field.width - 1} | `research/{field.evidence}` |"
                  for target, field in pinned]
    else:
        lines.append("None yet.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--check", action="store_true", help="fail if the checked-in report is stale")
    commands.add_parser("pin").add_argument("fixtures", nargs="+", type=Path)
    decode_parser = commands.add_parser("decode")
    decode_parser.add_argument("target", choices=TARGETS)
    decode_parser.add_argument("word", type=lambda text: int(text, 16))
    args = parser.parse_args(argv)

    if args.command == "report":
        text = report()
        if not args.check:
            REPORT.write_text(text)
            return 0
        if not REPORT.exists() or REPORT.read_text() != text:
            print(f"{REPORT.relative_to(ROOT.parent)} is stale; run python3 research/td_bitfields.py report", file=sys.stderr)
            return 1
        return 0
    if args.command == "decode":
        values, rest = decode(args.word, PINNED["MacCfg"][args.target])
        for name, value in values.items():
            print(f"{name} = {value}")
        try:
            print(f"fractional bits = {binary_point(args.word, args.target)}")
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"bits no pinned field claims: 0x{rest:08x}")
        return 0
    status = 0
    for path in args.fixtures:
        try:
            sweep = load_sweep(path)
        except (ValueError, OSError) as error:
            print(error, file=sys.stderr)
            status = 1
            continue
        print(f"{path}: {sweep['target']} {sweep['register']}, {len(sweep['samples'])} samples")
        for name, samples in sorted(field_samples(sweep).items()):
            try:
                fits = fitting_ranges(samples)
            except ValueError as error:
                print(f"  {name}: {error}")
                status = 1
                continue
            if not fits:
                print(f"  {name}: no bit range reads the expected value in every sample")
                status = 1
            for fit in fits:
                top = f"{fit.lsb + fit.min_width - 1}" if fit.min_width == fit.max_width else f"{fit.lsb + fit.min_width - 1} to {fit.lsb + fit.max_width - 1}"
                print(f"  {name}: lsb {fit.lsb}, msb {top}")
            if len(fits) > 1:
                print(f"  {name}: {len(fits)} positions fit; more samples are needed to pin it")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

# H18G emit probe: mul is a named gap; add emits a valid ANEP pack

Row G708 asks: does the compiler emit a valid h18 program-pack today, for one
control op (mul), statically validated? Emit-level answer, no silicon.

## mul at H18G: refused with the named gap

    $ ./build/mil-hwxc --mil mul.mil --model-root tests/models \
        --output out --target H18G --format anep --input x.fp16
    error [h18g.unsupported-program]: H18G lowers one fp16 matmul or
    biased/bias-free linear whose reduction is 256 or 1024 and whose
    columns tile by the pack width

The refusal is the compiler's own diagnostic (plugins/H14/ANEH14Compiler.mm,
compileH18G): H18G lowers exactly one matmul, one same-shape add, one linear
(biased or not), or elu under the experimental LUT flag. mul is outside the
surface and is rejected by name - not a crash, not a silent miscompile.

## the neighbor op emits and validates statically

add (same elementwise family, two fp16 [1,256] inputs, 1024-byte input file)
compiles clean:

    compiled target=H18G artifacts=1 format=anep
    -> manifest.json + program-0.anep (51616 bytes)

Static validation against ane/h18/ (omarchy-ane):

1. Magic: the pack opens 41 4e 45 50 ("ANEP") - the driver's
   ANE_H18_PROG_MAGIC 0x50454e41 (ane_h18.h:127).
2. Slot architecture: the manifest's iovaLayout slotCount=16 matches the
   ane_h18 resident table of 16 slots that the compiler's H18GProgram.h
   layout documents itself against.
3. Slot addressing: slotStride 393216 with bufsSpan 49152 / textSpan 16384
   reproduces the compiler's documented per-slot math (bufs run, 16 KiB
   aligned text, the proven 0x58000 kern gap), the arrangement the driver's
   loader maps per resident slot.
4. No H18G fixture ships in tests/fixtures (h13-anec / h14-anec / h15-hwx
   only); the H18G reference pack is the device-proven 256x256 matvec pack
   named in the compiler README. Static structure is the emit-level check
   this row asks for; device run remains the later gate.

## verdict

Emit verdict: mul at h18 = named compiler gap (h18g.unsupported-program;
surface = add / elu-experimental / matmul / linear). The H18G ANEP pipeline
itself emits a structurally valid pack for a supported op (add), statically
consistent with the ane_h18 driver's magic and resident-slot layout.

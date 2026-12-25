#!/usr/bin/env python3
"""Writes src/tiles.lphc: the AVX2 kernels that multiply one weight row with several vectors at once.

usage: gen_tiles.py > src/tiles.lphc

A weight row is unpacked once for all vectors of a tile, which is where the time goes in the kernels for one vector. Each
vector keeps the accumulators, and the order of additions, of the kernel for one vector in kernels.lphc and kquants.lphc,
so a tile gives the same bits, and the result does not depend on how a prompt is cut into batches.

Registers: rdi the row, rsi vector 0, rdx the distance between vectors, r9 three times that, r8 where result 0 goes,
r10 the distance between results, rcx what is left of the row.
"""
VEC = ["rsi", "rsi + rdx", "rsi + 2*rdx", "rsi + r9"]


def x(k, off=0):
    return f"[{VEC[k]} + {off}]" if off else f"[{VEC[k]}]"


def const(reg, value):
    return [f"mov eax, {value:#010x}", f"vmovd xmm{reg}, eax", f"vpbroadcastd ymm{reg}, xmm{reg}"]


def store(width, reg):
    out = [f"vmovss dword ptr [r8], xmm{reg}", f"vextractps dword ptr [r8 + r10], xmm{reg}, 1",
           f"vextractps dword ptr [r8 + 2*r10], xmm{reg}, 2"]
    if width == 4:
        out += ["lea rax, [r10 + 2*r10]", f"vextractps dword ptr [r8 + rax], xmm{reg}, 3"]
    return out + ["vzeroupper"]


def sum4(regs):
    """The eight float lanes of each register to four sums in xmm0, added as the kernels for one vector do."""
    out = []
    for r in regs:
        out += [f"vextractf128 xmm15, ymm{r}, 1", f"vaddps xmm{r}, xmm{r}, xmm15"]
    a, b, c, d = regs
    return out + [f"vhaddps xmm{a}, xmm{a}, xmm{b}", f"vhaddps xmm{c}, xmm{c}, xmm{d}", f"vhaddps xmm0, xmm{a}, xmm{c}"]


BLOCK_BYTES = {"Q8": 34, "Q4": 18, "Q5": 22}


def block32(kind, at, xat, acc, vectors=4):
    """One block of 32 values: accumulators acc to acc + 3."""
    if kind == "Q8":
        out = [f"vmovdqu ymm9, ymmword ptr [rdi + {at + 2}]"]
    elif kind == "Q5":
        # The low four bits, and 0xf0 above them where the fifth bit is 0: that is the value minus 16.
        out = [f"vmovdqu xmm9, xmmword ptr [rdi + {at + 6}]", "vpsrlw xmm10, xmm9, 4", "vinserti128 ymm9, ymm9, xmm10, 1",
               "vpand ymm9, ymm9, ymm14", f"vpbroadcastd ymm10, dword ptr [rdi + {at + 2}]",
               "vpshufb ymm10, ymm10, ymmword ptr [r11]", "vpor ymm10, ymm10, ymmword ptr [r11 + 32]",
               "vpcmpeqb ymm10, ymm10, ymm15", "vpandn ymm10, ymm10, ymmword ptr [r11 + 64]", "vpor ymm9, ymm9, ymm10"]
    else:
        out = [f"vmovdqu xmm9, xmmword ptr [rdi + {at + 2}]", "vpsrlw xmm10, xmm9, 4", "vinserti128 ymm9, ymm9, xmm10, 1",
               "vpand ymm9, ymm9, ymm14", "vpsubb ymm9, ymm9, ymm15"]
    out += ["vpsignb ymm8, ymm9, ymm9",
            f"movzx eax, word ptr [rdi + {at}]", "vmovd xmm13, eax", "vcvtph2ps xmm13, xmm13", "vbroadcastss xmm13, xmm13",
            f"movzx eax, word ptr {x(0, xat)}", "vmovd xmm11, eax"]
    out += [f"vpinsrw xmm11, xmm11, word ptr {x(k, xat)}, {k}" for k in range(1, vectors)]
    out += ["vcvtph2ps xmm11, xmm11", "vmulps xmm11, xmm11, xmm13", "vinsertf128 ymm11, ymm11, xmm11, 1"]
    for k in range(vectors):
        out += [f"vmovdqu ymm10, ymmword ptr {x(k, xat + 2)}", "vpsignb ymm10, ymm10, ymm9", "vpmaddubsw ymm10, ymm8, ymm10",
                "vpmaddwd ymm10, ymm10, ymm12", "vcvtdq2ps ymm10, ymm10", f"vpermilps ymm13, ymm11, {k * 0x55:#x}",
                f"vfmadd231ps ymm{acc + k}, ymm13, ymm10"]
    return out


def tile32(kind, vectors=4):
    width = BLOCK_BYTES[kind]
    out = [f"vxorps ymm{r}, ymm{r}, ymm{r}" for r in range(8)] + const(12, 0x00010001)
    if kind == "Q4":
        out += const(14, 0x0F0F0F0F) + const(15, 0x08080808)
    if kind == "Q5":
        out += const(14, 0x0F0F0F0F) + ["vpcmpeqd ymm15, ymm15, ymm15"]
    out += ["lea r9, [rdx + 2*rdx]", "2: cmp rcx, 2", "jl 3f"] + block32(kind, 0, 0, 0, vectors) + block32(kind, width, 34, 4, vectors)
    out += [f"add rdi, {2 * width}", "add rsi, 68", "sub rcx, 2", "jmp 2b", "3: test rcx, rcx", "jz 4f"]
    out += block32(kind, 0, 0, 0, vectors) + ["4: vaddps ymm0, ymm0, ymm4"]
    out += [f"vaddps ymm{k}, ymm{k}, ymm{k + 4}" for k in (1, 2, 3)]
    if vectors == 1:
        return out + sum4([0, 1, 2, 3]) + ["vmovd eax, xmm0", "vzeroupper"]
    return out + sum4([0, 1, 2, 3]) + store(4, 0)


def tile_float(half):
    """Three vectors with four accumulators each."""
    def load(at):
        return f"vcvtph2ps ymm12, xmmword ptr [rdi + {at // 2}]" if half else f"vmovups ymm12, ymmword ptr [rdi + {at}]"

    out = [f"vxorps ymm{r}, ymm{r}, ymm{r}" for r in range(12)] + ["2: cmp rcx, 32", "jl 3f"]
    for i in range(4):
        out += [load(32 * i)] + [f"vfmadd231ps ymm{4 * k + i}, ymm12, ymmword ptr {x(k, 32 * i)}" for k in range(3)]
    step = 64 if half else 128
    out += [f"add rdi, {step}", "add rsi, 128", "sub rcx, 32", "jmp 2b", "3: cmp rcx, 8", "jl 4f", load(0)]
    out += [f"vfmadd231ps ymm{4 * k}, ymm12, ymmword ptr {x(k)}" for k in range(3)]
    out += [f"add rdi, {step // 4}", "add rsi, 32", "sub rcx, 8", "jmp 3b", "4: vxorps ymm13, ymm13, ymm13"]
    for k in range(3):
        a = 4 * k
        out += [f"vaddps ymm{a}, ymm{a}, ymm{a + 1}", f"vaddps ymm{a + 2}, ymm{a + 2}, ymm{a + 3}",
                f"vaddps ymm{a}, ymm{a}, ymm{a + 2}"]
    return out + sum4([0, 4, 8, 13]) + store(3, 0)


def mix_f16():
    """32 columns of three outputs: output k += the sum over the rows of score[k][row] * row."""
    out = ["lea rax, [r10 + r10]"]
    at = ["r8", "r8 + r10", "r8 + rax"]
    out += [f"vmovups ymm{4 * k + i}, ymmword ptr [{at[k]} + {32 * i}]" for k in range(3) for i in range(4)]
    out += ["2: vbroadcastss ymm13, dword ptr [rsi]", "vbroadcastss ymm14, dword ptr [rsi + rdx]",
            "vbroadcastss ymm15, dword ptr [rsi + 2*rdx]"]
    for i in range(4):
        out += [f"vcvtph2ps ymm12, xmmword ptr [rdi + {16 * i}]"]
        out += [f"vfmadd231ps ymm{4 * k + i}, ymm{13 + k}, ymm12" for k in range(3)]
    out += ["add rdi, r11", "add rsi, 4", "dec rcx", "jnz 2b"]
    out += [f"vmovups ymmword ptr [{at[k]} + {32 * i}], ymm{4 * k + i}" for k in range(3) for i in range(4)]
    return out + ["vzeroupper"]


def finish_super(sum_reg, scale_reg):
    """Integer sums of ymm0 to ymm3 to four float32 totals in xmm0, and the scales of the vectors to scale_reg."""
    return ["vphaddd ymm0, ymm0, ymm1", "vphaddd ymm2, ymm2, ymm3", "vphaddd ymm0, ymm0, ymm2", "vextracti128 xmm1, ymm0, 1",
            "vpaddd xmm0, xmm0, xmm1", "vcvtdq2ps xmm0, xmm0", f"vmovss xmm{scale_reg}, dword ptr {x(0)}"] + [
            f"vinsertps xmm{scale_reg}, xmm{scale_reg}, dword ptr {x(k)}, {k * 16:#x}" for k in (1, 2, 3)]


def tile_q4k():
    out = ["lea r9, [rdx + 2*rdx]", "vxorps xmm11, xmm11, xmm11"] + const(9, 0x0F0F0F0F)
    # The scales to xmm10 and the minimums to xmm12, as int16.
    out += ["2: mov eax, dword ptr [rdi + 4]", "mov r11d, eax", "and eax, 0x3f3f3f3f", "shr r11d, 2", "and r11d, 0x30303030",
            "vmovd xmm10, eax", "mov eax, dword ptr [rdi + 12]", "and eax, 0x0f0f0f0f", "or eax, r11d",
            "vpinsrd xmm10, xmm10, eax, 1", "vpmovzxbw xmm10, xmm10",
            "mov eax, dword ptr [rdi + 8]", "mov r11d, eax", "and eax, 0x3f3f3f3f", "shr r11d, 2", "and r11d, 0x30303030",
            "vmovd xmm12, eax", "mov eax, dword ptr [rdi + 12]", "shr eax, 4", "and eax, 0x0f0f0f0f", "or eax, r11d",
            "vpinsrd xmm12, xmm12, eax, 1", "vpmovzxbw xmm12, xmm12"]
    out += [f"vpxor xmm{k}, xmm{k}, xmm{k}" for k in range(4)]
    for g in range(4):
        out += [f"vmovdqu ymm4, ymmword ptr [rdi + {16 + 32 * g}]", "vpsrlw ymm5, ymm4, 4", "vpand ymm4, ymm4, ymm9",
                "vpand ymm5, ymm5, ymm9", "vpbroadcastw ymm6, xmm10", "vpsrldq xmm10, xmm10, 2", "vpbroadcastw ymm7, xmm10",
                "vpsrldq xmm10, xmm10, 2"]
        for k in range(4):
            out += [f"vpmaddubsw ymm8, ymm4, ymmword ptr {x(k, 4 + 64 * g)}", "vpmaddwd ymm8, ymm8, ymm6",
                    f"vpaddd ymm{k}, ymm{k}, ymm8", f"vpmaddubsw ymm8, ymm5, ymmword ptr {x(k, 36 + 64 * g)}",
                    "vpmaddwd ymm8, ymm8, ymm7", f"vpaddd ymm{k}, ymm{k}, ymm8"]
    out += finish_super(11, 13)
    for k in range(4):
        out += [f"vmovdqu xmm{4 + k}, xmmword ptr {x(k, 260)}", f"vphaddw xmm{4 + k}, xmm{4 + k}, xmmword ptr {x(k, 276)}",
                f"vpmaddwd xmm{4 + k}, xmm{4 + k}, xmm12"]
    out += ["vphaddd xmm4, xmm4, xmm5", "vphaddd xmm6, xmm6, xmm7", "vphaddd xmm4, xmm4, xmm6", "vcvtdq2ps xmm4, xmm4",
            "vmovd xmm5, dword ptr [rdi]", "vcvtph2ps xmm5, xmm5", "vmovshdup xmm6, xmm5", "vbroadcastss xmm5, xmm5",
            "vbroadcastss xmm6, xmm6", "vmulps xmm5, xmm5, xmm13", "vmulps xmm5, xmm5, xmm0", "vaddps xmm11, xmm11, xmm5",
            "vmulps xmm6, xmm6, xmm13", "vmulps xmm6, xmm6, xmm4", "vsubps xmm11, xmm11, xmm6",
            "add rdi, 144", "add rsi, 292", "dec rcx", "jnz 2b"]
    return out + store(4, 11)


def tile_q6k():
    out = ["lea r9, [rdx + 2*rdx]", "vxorps xmm13, xmm13, xmm13"] + const(9, 0x0F0F0F0F) + const(10, 0x30303030)
    out += ["2: vpmovsxbw ymm4, xmmword ptr [rdi + 192]", "vpxor xmm5, xmm5, xmm5"]
    for k in range(4):
        # 32 * the sum of scale * the sum of its 16 values, for the offset of the 6-bit values
        out += [f"vpmaddwd ymm{k}, ymm4, ymmword ptr {x(k, 260)}", f"vpslld ymm{k}, ymm{k}, 5", f"vpsubd ymm{k}, ymm5, ymm{k}"]
    for c in range(2):
        out += [f"vmovdqu ymm4, ymmword ptr [rdi + {64 * c}]", f"vmovdqu ymm5, ymmword ptr [rdi + {64 * c + 32}]",
                f"vmovdqu ymm6, ymmword ptr [rdi + {128 + 32 * c}]", f"vpmovsxbw xmm12, qword ptr [rdi + {192 + 8 * c}]"]
        for g in range(4):
            low = "ymm4" if g % 2 == 0 else "ymm5"
            if g >= 2:
                out += [f"vpsrlw ymm7, {low}, 4"]
                low = "ymm7"
            out += [f"vpand ymm7, {low}, ymm9"]
            out += [["vpsllw ymm8, ymm6, 4"], ["vpsllw ymm8, ymm6, 2"], ["vmovdqa ymm8, ymm6"], ["vpsrlw ymm8, ymm6, 2"]][g]
            out += ["vpand ymm8, ymm8, ymm10", "vpor ymm7, ymm7, ymm8", "vpbroadcastw xmm8, xmm12", "vpsrldq xmm12, xmm12, 2",
                    "vpbroadcastw xmm11, xmm12", "vpsrldq xmm12, xmm12, 2", "vinserti128 ymm8, ymm8, xmm11, 1"]
            for k in range(4):
                out += [f"vpmaddubsw ymm11, ymm7, ymmword ptr {x(k, 4 + 128 * c + 32 * g)}", "vpmaddwd ymm11, ymm11, ymm8",
                        f"vpaddd ymm{k}, ymm{k}, ymm11"]
    out += finish_super(13, 14)
    out += ["movzx eax, word ptr [rdi + 208]", "vmovd xmm5, eax", "vcvtph2ps xmm5, xmm5", "vbroadcastss xmm5, xmm5",
            "vmulps xmm5, xmm5, xmm14", "vmulps xmm5, xmm5, xmm0", "vaddps xmm13, xmm13, xmm5",
            "add rdi, 210", "add rsi, 292", "dec rcx", "jnz 2b"]
    return out + store(4, 13)


def function(name, what, unit, code, table=False):
    clobbers = ", ".join(f'"{r}"' for r in ["rax", "rcx", "rdi", "rsi", "r9"] + ([] if table else ["r11"]) + [f"ymm{i}" for i in range(16)])
    body = "\n".join(f'            "{line}"' for line in code)
    return f'''
## {what}
@unsafe("asm: a row of {unit}, the vectors at x, x + stride and so on, and room for their results")
pub func {name}(row: int, x: int, stride: int, count: int, dst: int, step: int{", table: int" if table else ""}): void {{
    if const (target.arch == "x86_64" or target.arch == "x86-64" or target.arch == "amd64") {{
        asm {{
{body}
            in: "rdi" = row, "rsi" = x, "rdx" = stride, "rcx" = count, "r8" = dst, "r10" = step{', "r11" = table' if table else ""}
            clobbers: [{clobbers}, "memory", "cc"]
        }}
    }}
}}'''


print('''@mode(host.native)

# tiles - generated by tools/gen_tiles.py. Do not edit.
#
# AVX2 kernels that multiply one weight row with several vectors: result k goes to dst + k * step. They give the same bits
# as the kernels for one vector.''')
print(function("tileQ8", "Four vectors in Q8_0 with a row of Q8_0.", "count blocks of Q8_0, count above 0", tile32("Q8")))
print(function("tileQ4", "Four vectors in Q8_0 with a row of Q4_0.", "count blocks of Q4_0, count above 0", tile32("Q4")))
print(function("tileQ5", "Four vectors in Q8_0 with a row of Q5_0; table is Q5_TABLE of kernels.",
               "count blocks of Q5_0, count above 0", tile32("Q5"), True))
print('''
## One vector in Q8_0 with a row of Q5_0; the result is the bits of a float32.
@unsafe("asm: a row of count blocks of Q5_0, count above 0, and a vector")
pub func oneQ5(row: int, x: int, count: int, table: int): int {
    var r: int = 0;
    if const (target.arch == "x86_64" or target.arch == "x86-64" or target.arch == "amd64") {
        asm {
''' + "\n".join(f'            "{line}"' for line in tile32("Q5", 1) if not line.startswith("lea r9")) + '''
            out: r = "rax"
            in: "rdi" = row, "rsi" = x, "rcx" = count, "r11" = table
            clobbers: ["rcx", "rdi", "rsi", ''' + ", ".join(f'"ymm{i}"' for i in range(16)) + ''', "memory", "cc"]
        }
    }
    return r;
}''')
print(function("tileQ4K", "Four vectors in Q8_K with a row of Q4_K.", "count blocks of Q4_K, count above 0", tile_q4k()))
print(function("tileQ6K", "Four vectors in Q8_K with a row of Q6_K.", "count blocks of Q6_K, count above 0", tile_q6k()))
print(function("tileF32", "Three float32 vectors with a row of float32.", "count float32 values, a multiple of 8", tile_float(False)))
print(function("tileF16", "Three float32 vectors with a row of float16.", "count float16 values, a multiple of 8", tile_float(True)))
print('''
## Adds rows of float16 values to three outputs: 32 columns of the output at dst + k * step get the sum of
## score[row] * row over `count` rows that are `width` bytes apart; the scores of output k start at scores + k * stride.
@unsafe("asm: count rows, above 0, three rows of count scores, and room for 32 float32 values at each output")
pub func mixF16(rows: int, width: int, scores: int, stride: int, count: int, dst: int, step: int): void {
    if const (target.arch == "x86_64" or target.arch == "x86-64" or target.arch == "amd64") {
        asm {
''' + "\n".join(f'            "{line}"' for line in mix_f16()) + '''
            in: "rdi" = rows, "r11" = width, "rsi" = scores, "rdx" = stride, "rcx" = count, "r8" = dst, "r10" = step
            clobbers: ["rax", "rcx", "rdi", "rsi", ''' + ", ".join(f'"ymm{i}"' for i in range(16)) + ''', "memory", "cc"]
        }
    }
}''')

#!/usr/bin/env python3
"""CPU-only simulation of the per-warp kernel's coordinate guards.

Mirrors the index math of gemm_big_w8pc_perwarp_kernel for a given
(NN, NT, B) and shape to prove (a) every loaded weight/activation address lies
inside the padded buffers and (b) every epilogue shared-memory store lies
inside the dynamic shared allocation, including partial tail CTAs/tiles.
"""
import sys


def check(NN, NT, B, m, n, k, noldg=False):
    MSTEP = 8
    BM = 64 * NT
    BN = 16 * NN
    warps = B // 32
    npad = (n + 63) & ~63
    kpad = (k + 63) & ~63
    code_mpad = (m + 63) & ~63
    row_tiles = npad >> 4
    total_chunks = kpad >> 6
    swap = 1 if m > 512 else 0
    token_tiles = (m + BM - 1) // BM
    row_blocks = (npad + warps * BN - 1) // (warps * BN)
    grid = (row_blocks, token_tiles) if swap else (token_tiles, row_blocks)
    smem_elems = BM * (warps * BN + 8)
    w_elems = kpad // 64 * row_tiles * 1024
    a_elems = code_mpad * kpad
    max_tile64 = (code_mpad >> 6) - 1
    errors = []
    for gx in range(grid[0]):
        for gy in range(grid[1]):
            row_block, tok_block = (gx, gy) if swap else (gy, gx)
            row0 = row_block * (warps * NN) * 16
            token0 = tok_block * BM
            for w in range(warps):
                rt = row_block * (warps * NN) + w * NN
                if rt >= row_tiles:
                    rt = 0
                for ni in range(NN):
                    rtb = rt + ni
                    if rtb >= row_tiles:
                        rtb = 0  # per-tile clamp (rt_c1 in kernel)
                    if noldg:
                        continue
                    if rtb >= row_tiles:
                        errors.append(("weight_rt", rtb, row_tiles))
                    # main loop chunk 0 address bound for all chunks
                    if total_chunks and (rtb * 1024 + 512 + 15) >= w_elems:
                        errors.append(("weight_addr", rtb))
                act_valid = []
                for ti in range(NT):
                    tile64 = (token0 >> 6) + ti
                    act_valid.append(tile64 <= max_tile64)
                    t_used = min(tile64, max_tile64)
                    if total_chunks and not noldg and act_valid[-1]:
                        # mi=MSTEP-1 load at chunk=total_chunks-1: base + 4096*... + (MSTEP-1)*512 + 31*16 + 16
                        last_excl = (total_chunks - 1) * code_mpad * 64 + t_used * 4096 + (MSTEP - 1) * 512 + 32 * 16
                        if last_excl > a_elems:
                            errors.append(("act_addr", ti, last_excl, a_elems))
                for ni in range(NN):
                    base = rt + ni
                    if base >= row_tiles:
                        base = 0  # per-tile clamp in epilogue params
                    if base * 16 + 15 >= npad:
                        errors.append(("params", base))
                    for ti in range(NT):
                        for mi in range(MSTEP):
                            for tt in range(4):
                                tl0 = ti * 64 + mi * 8 + 2 * tt
                                # rows tl0..tl0+7 belong to the same g (each lane
                                # holds 4 rows: tl0, tl0+1 for l0 and l1); check
                                # all 8 rows of the group and both t columns.
                                for row in range(ti * 64 + mi * 8, ti * 64 + mi * 8 + 8):
                                    off = row * (warps * BN + 8) + w * NN * 16 + ni * 16 + 8 + 7
                                    if off >= smem_elems:
                                        errors.append(("smem", ti, mi, tt, off, smem_elems))
    return errors


CASES = {
    "t1x2b2": (1, 2, 128), "t2x1b2": (2, 1, 128), "t2x1b2_t256": (2, 1, 256),
    "t2x2": (2, 2, 256), "t2x2b2": (2, 2, 256), "t3x1b2": (3, 1, 128),
    "t4x1b2": (4, 1, 128), "t4x1b2_t256": (4, 1, 256),
    "t2x1b1_t128": (2, 1, 128),
}
if __name__ == "__main__":
    bad = 0
    for name, (nn, nt, b) in CASES.items():
        for m in (128, 255, 256, 257, 511, 512, 513, 640, 1024, 2048, 4096):
            for n, k in ((130, 300), (1024, 512), (1280, 6656), (9984, 6656)):
                errs = check(nn, nt, b, m, n, k)
                if errs:
                    bad += 1
                    print("FAIL", name, m, n, k, errs[:3])
    print("tail_guard static simulation:", "PASS" if bad == 0 else f"FAIL {bad}")
    sys.exit(1 if bad else 0)

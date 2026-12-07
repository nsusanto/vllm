# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portable Triton NVFP4 K/V page codec for MiniMax-M3 on ROCm (gfx1250).

Same page bytes as the gfx950 FlyDSL kernels (see
`tests/kernels/attention/minimax_m3_nvfp4_ref.py`): a 128-token page is
`[K side | V side]`; a side holds every KV head's e2m1 data (8192 B per head)
and then every head's e4m3 block scales (1024 B per head). K data is
token-major with swizzled scales, V data is token-octet-major (a byte holds
two consecutive tokens of one dim) with `[group][token]` scales.

`nvfp4_k_tile` / `nvfp4_v_tile` decode a page into the tiles the Triton sparse
attention kernels multiply; `minimax_m3_nvfp4_kv_insert` quantizes K / V into
the pages with the same math as the reference (bit-exact).
"""

import torch

from vllm.triton_utils import tl, triton

BLOCK = 128
HEAD_DIM = 128
HEAD_DATA_BYTES = BLOCK * HEAD_DIM // 2  # 8192
HEAD_SCALE_BYTES = BLOCK * HEAD_DIM // 16  # 1024
HEAD_BYTES = HEAD_DATA_BYTES + HEAD_SCALE_BYTES  # 9216


@triton.jit
def _e2m1_value(code):
    """E2M1 nibble (int32, 0..15) -> fp32."""
    mag = code & 7
    v = tl.where(
        mag < 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))),
    )
    return tl.where((code & 8) != 0, -v, v)


@triton.jit
def _e4m3_value(b):
    """Non-negative e4m3fn byte (int32) -> fp32, without fp8 hardware types."""
    e = (b >> 3) & 15
    m = (b & 7).to(tl.float32)
    normal = (1.0 + m * 0.125) * tl.exp2((e - 7).to(tl.float32))
    return tl.where(e == 0, m * 0.001953125, normal)  # subnormal: m * 2^-9


@triton.jit
def nvfp4_k_tile(page_ptr, kh, num_kv_heads, off_d, off_n, mask):
    """K of head `kh` as fp32 `[D, N]` (dims x tokens) from a page base pointer."""
    d = off_d[:, None]
    t = off_n[None, :]
    data = tl.load(page_ptr + kh * 8192 + t * 64 + d // 2, mask=mask, other=0)
    code = (data.to(tl.int32) >> ((d % 2) * 4)) & 15
    g = d // 16
    r = t % 32
    n = 4 * (r // 8) + r % 4
    sb = ((((t // 32) * 4 + g // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + g % 2
    s = tl.load(
        page_ptr + num_kv_heads * 8192 + kh * 1024 + sb, mask=mask, other=0
    ).to(tl.int32)
    return _e2m1_value(code) * _e4m3_value(s)


@triton.jit
def nvfp4_v_tile(page_ptr, kh, num_kv_heads, off_n, off_d, mask):
    """V of head `kh` as fp32 `[N, D]` (tokens x dims) from a page base pointer."""
    side = page_ptr + num_kv_heads * 9216
    t = off_n[:, None]
    d = off_d[None, :]
    data = tl.load(
        side + kh * 8192 + (t // 8) * 512 + d * 4 + (t % 8) // 2, mask=mask, other=0
    )
    code = (data.to(tl.int32) >> ((t % 2) * 4)) & 15
    s = tl.load(
        side + num_kv_heads * 8192 + kh * 1024 + (d // 16) * 128 + t,
        mask=mask,
        other=0,
    ).to(tl.int32)
    return _e2m1_value(code) * _e4m3_value(s)


@triton.jit
def _e4m3_rne_byte(x):
    """fp32 in [0, 448] -> e4m3fn byte, round to nearest even (integer math)."""
    bits = x.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 255
    man = bits & 0x7FFFFF
    # Normal e4m3 (unbiased exponent >= -6): keep 3 mantissa bits.
    m3 = man >> 20
    rem = man & 0xFFFFF
    up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))
    normal = ((exp - 127 + 7) << 3) + m3 + up.to(tl.int32)  # carry rolls into exp
    # Subnormal e4m3 (x < 2^-6): x / 2^-9 rounded to nearest even, 0..8.
    y = x * 512.0
    f = tl.floor(y)
    frac = y - f
    fi = f.to(tl.int32)
    sub = fi + ((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1))).to(tl.int32)
    return tl.where(exp < 127 - 6, sub, normal)


@triton.jit
def _e2m1_code(y):
    """fp32 -> E2M1 nibble: nearest grid value, ties to the even code, saturating."""
    a = tl.abs(y)
    mag = tl.where(
        a <= 0.25,
        0,
        tl.where(
            a < 0.75,
            1,
            tl.where(
                a <= 1.25,
                2,
                tl.where(
                    a < 1.75,
                    3,
                    tl.where(a <= 2.5, 4, tl.where(a < 3.5, 5, tl.where(a <= 5.0, 6, 7))),
                ),
            ),
        ),
    )
    sign = (y.to(tl.int32, bitcast=True) >> 31) & 1
    return mag | (sign << 3)


@triton.jit
def _quant_row(x, gs):
    """fp32 `[8, 16]` groups -> (codes int32 `[8, 16]`, scale bytes int32 `[8]`)."""
    inv_gs = 1.0 / gs
    amax = tl.max(tl.abs(x), axis=1)
    sf = tl.minimum(amax * 0.16666667163372040 * inv_gs, 448.0)  # RN_f32(1/6)
    sb = _e4m3_rne_byte(sf)
    sv = _e4m3_value(sb)
    q = tl.where(sv != 0.0, 1.0 / (gs * sv), 0.0)
    return _e2m1_code(x * q[:, None]), sb


@triton.jit
def _nvfp4_kv_insert_kernel(
    k_ptr,  # [n, Hkv, 128] (any strides; last dim contiguous)
    v_ptr,
    slot_ptr,  # [n] int64, < 0 skips
    cache_ptr,  # uint8 pages
    k_scale_ptr,  # fp32 [1]
    v_scale_ptr,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_page,
    num_kv_heads,
):
    tok = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(slot_ptr + tok)
    if slot < 0:
        return
    page = slot // 128
    t = (slot % 128).to(tl.int32)
    page_ptr = cache_ptr + page.to(tl.int64) * stride_page

    gi = tl.arange(0, 8)
    ei = tl.arange(0, 16)
    dims = gi[:, None] * 16 + ei[None, :]  # [8, 16]

    # ---- K: own 64 data bytes + 8 swizzled scale bytes ----
    k = tl.load(k_ptr + tok * stride_kn + kh * stride_kh + dims).to(tl.float32)
    kc, ksb = _quant_row(k, tl.load(k_scale_ptr).to(tl.float32))
    lo, hi = tl.split(tl.reshape(kc, (64, 2)))
    kbytes = (lo | (hi << 4)).to(tl.uint8)
    tl.store(page_ptr + kh * 8192 + t * 64 + tl.arange(0, 64), kbytes)
    r = t % 32
    n = 4 * (r // 8) + r % 4
    sb_off = ((((t // 32) * 4 + gi // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + gi % 2
    tl.store(page_ptr + num_kv_heads * 8192 + kh * 1024 + sb_off, ksb.to(tl.uint8))

    # ---- V: one nibble in each of 128 words shared with the token's octet ----
    v = tl.load(v_ptr + tok * stride_vn + kh * stride_vh + dims).to(tl.float32)
    vc, vsb = _quant_row(v, tl.load(v_scale_ptr).to(tl.float32))
    side = page_ptr + num_kv_heads * 9216
    word_ptr = (side + kh * 8192 + (t // 8) * 512 + dims * 4).to(
        tl.pointer_type(tl.int32)
    )
    sh = (t % 8) * 4
    clear = ~(15 << sh)
    # Each token touches only its own nibble, so and-then-or is race free.
    tl.atomic_and(word_ptr, tl.full((8, 16), 0, tl.int32) + clear, sem="relaxed")
    tl.atomic_or(word_ptr, vc << sh, sem="relaxed")
    tl.store(side + num_kv_heads * 8192 + kh * 1024 + gi * 128 + t, vsb.to(tl.uint8))


def minimax_m3_nvfp4_kv_insert(
    k: torch.Tensor,  # [n, Hkv, 128] bf16 (normed + roped)
    v: torch.Tensor,  # [n, Hkv, 128] bf16
    kv_cache: torch.Tensor,  # [blocks, 2*Hkv, 128, 72] uint8
    slot_mapping: torch.Tensor,  # [n] int64
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Quantize K / V into NVFP4 pages (FlyDSL byte layout); slots < 0 skip."""
    n, num_kv_heads, head_dim = k.shape
    if n == 0 or kv_cache.numel() == 0:
        return
    assert head_dim == HEAD_DIM and v.shape == k.shape
    assert k.stride(2) == 1 and v.stride(2) == 1
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1] == 2 * num_kv_heads
    assert kv_cache.stride(0) % 4 == 0
    assert kv_cache.stride(1) == BLOCK * 72 and kv_cache.stride(3) == 1
    _nvfp4_kv_insert_kernel[(n, num_kv_heads)](
        k,
        v,
        slot_mapping,
        kv_cache,
        k_scale,
        v_scale,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        kv_cache.stride(0),
        num_kv_heads,
        num_warps=1,
    )


# ---------------------------------------------------------------------------
# Index-K pages: `[128 tokens x 64 B e2m1][128 tokens x 8 B e4m3 scales]`,
# token-major, no swizzle, no global scale (the FlyDSL index page bytes).
# ---------------------------------------------------------------------------
@triton.jit
def nvfp4_index_tile(page_ptr, t, d):
    """Index keys at (token `t`, dim `d`) broadcast index tensors -> fp32."""
    data = tl.load(page_ptr + t * 64 + d // 2)
    code = (data.to(tl.int32) >> ((d % 2) * 4)) & 15
    s = tl.load(page_ptr + 8192 + t * 8 + d // 16).to(tl.int32)
    return _e2m1_value(code) * _e4m3_value(s)


@triton.jit
def _nvfp4_index_insert_kernel(
    k_ptr,  # [n, 128] (last dim contiguous)
    slot_ptr,  # [n] int64, < 0 skips
    cache_ptr,  # uint8 index pages
    stride_kn,
    stride_page,
):
    tok = tl.program_id(0)
    slot = tl.load(slot_ptr + tok)
    if slot < 0:
        return
    page = slot // 128
    t = (slot % 128).to(tl.int32)
    page_ptr = cache_ptr + page.to(tl.int64) * stride_page
    gi = tl.arange(0, 8)
    dims = gi[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(k_ptr + tok * stride_kn + dims).to(tl.float32)
    codes, sb = _quant_row(x, 1.0)
    lo, hi = tl.split(tl.reshape(codes, (64, 2)))
    tl.store(page_ptr + t * 64 + tl.arange(0, 64), (lo | (hi << 4)).to(tl.uint8))
    tl.store(page_ptr + 8192 + t * 8 + gi, sb.to(tl.uint8))


def minimax_m3_nvfp4_index_insert(
    index_k: torch.Tensor,  # [n, 128] bf16 (normed + roped)
    index_cache: torch.Tensor,  # [blocks, 128, 72] uint8
    slot_mapping: torch.Tensor,  # [n] int64
) -> None:
    """Quantize index keys into NVFP4 index pages; slots < 0 skip."""
    n = index_k.shape[0]
    if n == 0 or index_cache.numel() == 0:
        return
    assert index_k.shape[1] == HEAD_DIM and index_k.stride(1) == 1
    assert index_cache.dtype == torch.uint8
    assert index_cache.stride(1) == 72 and index_cache.stride(2) == 1
    _nvfp4_index_insert_kernel[(n,)](
        index_k,
        slot_mapping,
        index_cache,
        index_k.stride(0),
        index_cache.stride(0),
        num_warps=1,
    )

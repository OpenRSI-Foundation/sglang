"""Hopper expert GEMMs and decode attention, and the MTP verify commit."""

import functools
import sys
import types

import pytest
import torch

from sglang.kernels.ops.attention import inkling2_decode_attention_sm90 as sm90_attn
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.srt.models.inkling2_mtp import Inkling2ForConditionalGenerationMTP
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=65, stage="base-b-kernel-unit", runner_config="1-gpu-large")


EXPERTS, LOCAL, TOP_K = 64, 8, 8


def _fake_model(req_pool_size, hidden):
    model = types.SimpleNamespace(
        _f_rnn_buf=torch.full((req_pool_size + 1, hidden), -1.0, device="cuda")
    )

    def store_f_rnn(req_pool_indices, rows):
        model._f_rnn_buf.index_copy_(0, req_pool_indices.view(-1).long(), rows)

    model.store_f_rnn = store_f_rnn
    return model


@pytest.mark.parametrize("valid_mask", [None, "gated"])
def test_store_verify_commit_routes_invalid_rows_to_sink(valid_mask):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    req_pool_size, hidden, stride, bs, real_bs = 16, 8, 4, 6, 3
    model = _fake_model(req_pool_size, hidden)
    verify_hidden = torch.arange(
        bs * stride * hidden, dtype=torch.float32, device="cuda"
    ).view(bs * stride, hidden)
    req_pool_indices = torch.tensor([5, 2, 9, 0, 0, 0], device="cuda")
    commit_lens = torch.tensor([1, 4, 2, 0, 1, 3], dtype=torch.int32, device="cuda")
    valid = torch.arange(bs, device="cuda") < real_bs if valid_mask == "gated" else None
    num_rows = bs if valid is not None else real_bs

    Inkling2ForConditionalGenerationMTP.store_verify_commit(
        model,
        req_pool_indices=req_pool_indices[:num_rows],
        verify_hidden=verify_hidden[: num_rows * stride],
        commit_lens=commit_lens[:num_rows],
        stride=stride,
        valid=valid,
    )

    expected = torch.full((req_pool_size + 1, hidden), -1.0, device="cuda")
    rows = verify_hidden.view(bs, stride, hidden)
    for i in range(real_bs):
        expected[req_pool_indices[i]] = rows[i, commit_lens[i] - 1]
    buf = model._f_rnn_buf
    assert torch.equal(buf[:req_pool_size], expected[:req_pool_size])
    if valid is None:
        assert torch.equal(buf[req_pool_size], expected[req_pool_size])


# A global layer at a TP4 rank of Inkling 2 Small: 2 KV heads, 6 query heads each.
HEADS_K, GROUP, HEAD_DIM, REL_EXTENT, PAGE = 2, 6, 128, 1024, 128


def _random_kv(slots):
    # A random power-of-two magnitude per 32-element block varies every scale byte.
    x = torch.randn(slots, HEADS_K, HEAD_DIM // 32, 32, device="cuda")
    x *= 2.0 ** torch.randint(-2, 3, (*x.shape[:3], 1), device="cuda")
    return x.view(slots, HEADS_K, HEAD_DIM).bfloat16()


def _dequant_mxfp8(data, scale):
    # The pool stores the UE8M0 byte of slot t, elements 32j..32j+31,
    # at scale[page, head, t % 32, t // 32, j].
    pages, page, heads, dim = data.shape
    exp = scale.view(torch.uint8).permute(0, 3, 2, 1, 4)
    exp = exp.reshape(pages, page, heads, dim // 32, 1).float()
    out = data.float().view(pages, page, heads, dim // 32, 32) * torch.exp2(exp - 127)
    return out.view(data.shape).bfloat16()


@pytest.mark.parametrize("qlen", [1, 8])
def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant(qlen, monkeypatch):
    """The MXFP8 cache reads the same values as the BF16 cache it dequantizes to."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    # A BF16 verify of 16 to 64 rows splits its keys into unmasked interior tiles,
    # so its partials differ from the MXFP8 cache's; keep both on the masked tiles.
    monkeypatch.setattr(sm90_attn, "_verify_path", lambda *_: (0, False))
    torch.manual_seed(0)
    seq_lens = torch.tensor([2900, 1537, 130], dtype=torch.int32, device="cuda")
    seq_pages = [-(-n // PAGE) for n in seq_lens.tolist()]
    num_pages = 1 + sum(seq_pages)
    # Page 0 is the pool's reserved padding page. 64 columns (8192 keys) put
    # decode on 128-key tiles and verify on 32-key tiles.
    page_table = torch.zeros((len(seq_pages), 64), dtype=torch.int32, device="cuda")
    shuffled = (torch.randperm(num_pages - 1, device="cuda") + 1).int()
    for row, ids in zip(page_table, shuffled.split(seq_pages)):
        row[: len(ids)] = ids
    k8 = torch.zeros(
        (num_pages, PAGE, HEADS_K, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda"
    )
    v8 = torch.zeros_like(k8)
    k_scale = torch.zeros(
        (num_pages, HEADS_K, 32, PAGE // 32, HEAD_DIM // 32),
        dtype=torch.float8_e8m0fnu,
        device="cuda",
    )
    v_scale = torch.zeros_like(k_scale)
    quant_store_kv_mxfp8(
        k=_random_kv(num_pages * PAGE),
        v=_random_kv(num_pages * PAGE),
        loc=torch.arange(num_pages * PAGE, device="cuda"),
        k_cache=k8.flatten(0, 1),
        v_cache=v8.flatten(0, 1),
        sfk=k_scale,
        sfv=v_scale,
        page_size=PAGE,
    )
    q = torch.randn(len(seq_pages) * qlen, HEADS_K * GROUP, HEAD_DIM, device="cuda")
    attend = functools.partial(
        sm90_attn.decode_partials,
        q=q.bfloat16(),
        page_table=page_table,
        seqused_k=seq_lens,
        rel_bias=torch.randn(*q.shape[:2], REL_EXTENT, device="cuda").bfloat16(),
        softmax_scale=HEAD_DIM**-0.5,
    )
    mxfp8 = attend(k_cache=k8, v_cache=v8, k_scale=k_scale, v_scale=v_scale)
    bf16 = attend(
        k_cache=_dequant_mxfp8(k8, k_scale), v_cache=_dequant_mxfp8(v8, v_scale)
    )
    torch.testing.assert_close(mxfp8, bf16, rtol=0, atol=0)


_E2M1_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _make_nvfp4_weights(num_experts, n, k, device):
    nibbles = torch.randint(
        0, 16, (num_experts, n, k), dtype=torch.uint8, device=device
    )
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    scale_raw = torch.randint(
        0, 127, (num_experts, n, k // 16), dtype=torch.uint8, device=device
    )
    # Force explicit zero scales to verify zero-guarding in nvfp4_scale.
    scale_raw[:, 0, 0] = 0
    scales = scale_raw.view(torch.float8_e4m3fn)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
    vals = lut[nibbles.long()].view(num_experts, n, k // 16, 16)
    ref = (vals * scales.float().unsqueeze(-1)).view(num_experts, n, k).bfloat16()
    return packed, scales, ref


def _make_mxfp8_weights(num_experts, n, k, device):
    w = (torch.randn((num_experts, n, k), device=device) * 1.5).to(torch.float8_e4m3fn)
    exp = torch.randint(
        120, 134, (num_experts, n, k // 32), dtype=torch.uint8, device=device
    )
    ref = (
        (
            w.float().view(num_experts, n, k // 32, 32)
            * torch.exp2(exp.float() - 127.0)[..., None]
        )
        .view(num_experts, n, k)
        .bfloat16()
    )
    return w, exp, ref


@pytest.mark.parametrize("shape", [(4, 128, 80), (4, 256, 128)])
def test_marlin_dequant_nvfp4_exact(shape):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(0)
    packed, scales, ref = _make_nvfp4_weights(*shape, device="cuda")
    marlin = marlin_sm90.repack(packed, scales)
    out = marlin_sm90.dequant(marlin, shape[1], shape[2])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(4, 128, 96), (4, 256, 128)])
def test_marlin_dequant_mxfp8_exact(shape):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(1)
    w, exp, ref = _make_mxfp8_weights(*shape, device="cuda")
    marlin = marlin_sm90.repack_mxfp8(w, exp)
    out = marlin_sm90.dequant(marlin, shape[1], shape[2])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("inter", [1152, 2304])
def test_swiglu_fake_quantize_sorted_parity(nvfp4, inter):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    torch.manual_seed(2)
    tokens, top_k, num_global, num_local, start = 64, 8, 32, 8, 8
    n = tokens * top_k
    ids = torch.randint(
        0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
    )
    weights = torch.rand((tokens, top_k), dtype=torch.float32, device="cuda")
    flat = ids.flatten()
    gammas = weights.flatten()
    sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
    _, offsets_all, _, _ = compute_grouped_gemm_metadata(
        sorted_ids, num_global, block_size_m=128
    )
    offsets = offsets_all[start : start + num_local + 1]
    dst2src = perm.to(torch.int32)
    base = int(offsets[0].item())
    local_rows = int((offsets[-1] - offsets[0]).item())

    acc_src = torch.randn((n, 2 * inter), dtype=torch.bfloat16, device="cuda")
    acc_sorted = torch.empty_like(acc_src)
    acc_sorted[:local_rows] = acc_src[dst2src[base : base + local_rows].long()]
    caps = (4.0, 25.0)
    if nvfp4:
        x_amax = torch.rand(tokens, dtype=torch.float32, device="cuda") + 0.5
        w_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        ref_y, ref_amax = marlin_sm90.swiglu_fake_quantize(
            acc_src,
            flat,
            gammas,
            (x_amax, w_amax, w_denom),
            start,
            num_local,
            top_k,
            caps,
        )
        got_y, got_amax = marlin_sm90.swiglu_fake_quantize_sorted(
            acc_sorted,
            flat,
            dst2src,
            gammas,
            offsets,
            (x_amax, w_amax, w_denom),
            start,
            num_local,
            top_k,
            caps,
        )
        idx = dst2src[base : base + local_rows].long()
        torch.testing.assert_close(got_y[:local_rows], ref_y[idx], rtol=0, atol=0)
        torch.testing.assert_close(got_amax[:local_rows], ref_amax[idx], rtol=0, atol=0)
    else:
        ref_y = marlin_sm90.swiglu_fake_quantize_mxfp8(
            acc_src, flat, gammas, start, num_local, caps
        )
        got_y = marlin_sm90.swiglu_fake_quantize_sorted_mxfp8(
            acc_sorted, dst2src, gammas, offsets, num_local, caps
        )
        idx = dst2src[base : base + local_rows].long()
        torch.testing.assert_close(got_y[:local_rows], ref_y[idx], rtol=0, atol=0)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("routing_mode", ["balanced", "skewed", "empty_rank"])
def test_grouped_source_parity_and_cuda_graph(nvfp4, routing_mode):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("needs SM90 with torch._grouped_mm")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    torch.manual_seed(3)
    tokens, top_k, num_global, num_local, start = 128, 8, 32, 8, 8
    hidden, inter = 256, 128
    caps = (4.0, 25.0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    )

    if nvfp4:
        w13_p, w13_s, _ = _make_nvfp4_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_nvfp4_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack(w2_p, w2_s)
        w13_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w2_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w13_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    else:
        w13_p, w13_s, _ = _make_mxfp8_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_mxfp8_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack_mxfp8(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack_mxfp8(w2_p, w2_s)
        w13_amax = w2_amax = w13_denom = w2_denom = None

    def make_ids(mode):
        if mode == "balanced":
            return torch.randint(
                0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
            )
        if mode == "skewed":
            # Only 2 local experts receive tokens; mimics single-token dummy capture.
            ids = torch.full((tokens, top_k), start, dtype=torch.int32, device="cuda")
            ids[:, 1] = start + 3
            ids[:, 2:] = 0
            return ids
        return torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

    def run_baseline(x_in, ids_in, w_in):
        flat = ids_in.flatten()
        sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
        counts_all, offsets_all, _, _ = compute_grouped_gemm_metadata(
            sorted_ids, num_global, block_size_m=128
        )
        counts = counts_all[start : start + num_local]
        offsets = offsets_all[start : start + num_local + 1]
        dst2src = perm.to(torch.int32)
        routing = marlin_sm90.route(counts, offsets, flat.numel(), tokens, dst2src)
        if nvfp4:
            xq, x_amax = experts_sm90.fake_quantize(x_in.contiguous())
        else:
            xq = experts_sm90.fake_quantize_mxfp8(x_in.contiguous())
        acc = marlin_sm90.gemm(xq, marlin_w13, 2 * inter, routing, top_k)
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize(
                acc,
                flat,
                w_in.flatten(),
                (x_amax, w13_amax, w13_denom),
                start,
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_mxfp8(
                acc, flat, w_in.flatten(), start, num_local, caps
            )
            scales = (None, None, None)
        down = marlin_sm90.gemm(h, marlin_w2, hidden, routing, 1)
        return marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)

    def run_grouped(x_in, ids_in, w_in):
        flat = ids_in.flatten()
        sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
        _, offsets_all, _, _ = compute_grouped_gemm_metadata(
            sorted_ids, num_global, block_size_m=128
        )
        offsets = offsets_all[start : start + num_local + 1]
        dst2src = perm.to(torch.int32)
        local_offs = (offsets[1:] - offsets[0]).to(torch.int32)
        if nvfp4:
            xq, x_amax = experts_sm90.fake_quantize(x_in.contiguous())
        else:
            xq = experts_sm90.fake_quantize_mxfp8(x_in.contiguous())
        x_sorted, local_src2dst = marlin_sm90.gather_local_rows(
            xq, dst2src, offsets, top_k
        )
        w13_bf16 = marlin_sm90.dequant(marlin_w13, 2 * inter, hidden)
        acc = torch._grouped_mm(
            x_sorted,
            w13_bf16.transpose(1, 2),
            offs=local_offs,
            out_dtype=torch.bfloat16,
        )
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize_sorted(
                acc,
                flat,
                dst2src,
                w_in.flatten(),
                offsets,
                (x_amax, w13_amax, w13_denom),
                start,
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_sorted_mxfp8(
                acc, dst2src, w_in.flatten(), offsets, num_local, caps
            )
            scales = (None, None, None)
        w2_bf16 = marlin_sm90.dequant(marlin_w2, hidden, inter)
        down = torch._grouped_mm(
            h, w2_bf16.transpose(1, 2), offs=local_offs, out_dtype=torch.bfloat16
        )
        return marlin_sm90.sorted_partial(
            down, flat, local_src2dst, scales, start, num_local, top_k
        )

    # Capture with skewed dummy routing, replay with target routing_mode.
    static_x = x.clone()
    static_ids = make_ids("skewed")
    static_w = weights.clone()
    # Warmup outside capture so JIT kernels compile cleanly.
    _ = run_grouped(static_x, static_ids, static_w)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run_grouped(static_x, static_ids, static_w)

    live_ids = make_ids(routing_mode)
    static_ids.copy_(live_ids)
    graph.replay()
    torch.cuda.synchronize()

    ref = run_baseline(x, live_ids, weights)
    if routing_mode == "empty_rank":
        torch.testing.assert_close(static_out, ref, rtol=0, atol=0)
    else:
        torch.testing.assert_close(static_out, ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

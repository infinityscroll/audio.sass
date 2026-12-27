"""CPU semantic API doubles, never imported in the operator or benchmark."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
from audio_sass.controls import FlashAttention, FlashInfer
from audio_sass.layout import D, H, PAST, Q
from audio_sass.oracle import chronological, same_bits


class Wrapper:
    def __init__(self, workspace, **kw):
        assert workspace.nbytes == 128 << 20 and kw["use_cuda_graph"] and kw["backend"] == "fa2"
        self.args = kw
        self.plans = 0

    def plan(self, qptr, kptr, idx, last, h, kv, d, page, **options):
        assert (h, kv, d) == (H, H, D) and options["q_data_type"] == torch.bfloat16
        assert options["pos_encoding_mode"] == "NONE" and not options["use_fp16_qk_reduction"]
        assert options["custom_mask"].numel() == Q * 768 and options["sm_scale"] == 0.125
        self.plans += 1
        for key, value in (
            ("qo_indptr", qptr),
            ("paged_kv_indptr", kptr),
            ("paged_kv_indices", idx),
            ("paged_kv_last_page_len", last),
        ):
            self.args[key + "_buf"].copy_(value)

    def run(self, q, planes):
        raw = self.args["custom_mask_buf"].numpy()
        valid = torch.from_numpy(np.unpackbits(raw, bitorder="little")).bool().view(Q, 768)
        k, v = (x.reshape(-1, H, D) for x in planes)
        logits = torch.einsum("ihd,thd->hit", q.float(), k.float()) * 0.125
        probs = logits.masked_fill(~valid, -torch.inf).softmax(-1)
        return torch.einsum("hit,thd->ihd", probs, v.float()).bfloat16()


def append(k, v, batch, slots, planes, idx, kptr, last, kv_layout):
    assert slots.dtype == batch.dtype == torch.int32 and not batch.any()
    assert kv_layout == "NHD" and int(last) == planes[0].size(1)
    assert kptr.tolist() == [0, len(idx)] and idx.tolist() == list(range(len(idx)))
    for x, new in zip(planes, (k, v)):
        x.view(-1, H, D).index_copy_(0, slots.long(), new)


def fa(q, kc, vc, *, k, v, cache_seqlens, block_table, causal, softmax_scale, window_size, num_splits):
    assert causal and softmax_scale == 0.125 and window_size == (749, 0) and num_splits == 4
    n = int(cache_seqlens)
    logical = torch.arange(n + Q)
    block = block_table[0, logical // 256]
    offset = logical % 256
    for dst, src in ((kc, k), (vc, v)):
        dst[block[-Q:], offset[-Q:]] = src[0]
    keys, values = (a[block, offset] for a in (kc, vc))
    return chronological(q[0], keys[:n], values[:n], keys[n:], values[n:])[None]


class ControlTests(unittest.TestCase):
    @torch.inference_mode()
    def test_real_call_sites_against_cpu_api_doubles(self):
        modules = {
            "flash_attn": SimpleNamespace(flash_attn_with_kvcache=fa),
            "flashinfer": SimpleNamespace(),
            "flashinfer.page": SimpleNamespace(append_paged_kv_cache=append),
            "flashinfer.prefill": SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=Wrapper),
        }
        with patch.dict("sys.modules", modules), patch("audio_sass.controls._require"):
            ctrls = [
                FlashAttention("cpu", "split4"),
                FlashInfer("cpu", "page16"),
                FlashInfer("cpu", "page4"),
            ]
        rng = torch.Generator().manual_seed(19)
        for seen in (0, 156, 748, 752, 766, 768, 1005, 1022, 2048, 45124):
            q, k, v = torch.randn(3, Q, H, D, generator=rng).bfloat16()
            past = min(PAST, seen)
            old = torch.randn(2, past, H, D, generator=rng).bfloat16()
            ref = chronological(q, *old, k, v)
            for ctrl in ctrls:
                ring = torch.zeros(2, ctrl.capacity, H, D, dtype=torch.bfloat16)
                ring[:, torch.arange(seen - past, seen) % ctrl.capacity] = old
                pos = torch.arange(seen, seen + Q)[None]
                out = ctrl.layer(q, k, v, ring, ctrl.prepare(pos))
                torch.testing.assert_close(out.float(), ref.float(), rtol=0.01, atol=0.001)
                self.assertTrue(same_bits(ring[:, pos[0] % ctrl.capacity], torch.stack([k, v])))
        self.assertEqual([c.wrapper.plans for c in ctrls[1:]], [1, 1])


if __name__ == "__main__":
    unittest.main()

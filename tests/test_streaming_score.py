# Copyright (c) Microsoft
# Licensed under The MIT License [see LICENSE for details]

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available(), "Streaming scores require CUDA")
class TestStreamingScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load only this Triton kernel, without unrelated compiled extensions.
        path = (
            Path(__file__).resolve().parents[1] / "minference/ops/streaming_kernel.py"
        )
        spec = importlib.util.spec_from_file_location("_streaming_score_kernel", path)
        cls.streaming = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.streaming
        cls.addClassCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(cls.streaming)

    def test_query_and_key_tails(self):
        streaming = self.streaming
        for q_len, k_len, block in (
            (1, 64, 64),
            (10, 128, 64),
            (65, 128, 64),
            (64, 64, 64),
            (65, 65, 64),
            (64, 65, 64),
            (96, 128, 32),
        ):
            with self.subTest(q_len=q_len, k_len=k_len, block=block):
                padded = math.ceil(q_len / 64) * 64
                q = torch.zeros((1, 2, padded, 64), device="cuda", dtype=torch.float16)
                k = torch.zeros((1, 1, k_len, 64), device="cuda", dtype=q.dtype)
                m = torch.full((1, 2, padded), math.log2(k_len), device="cuda")
                with patch.multiple(streaming, _BLOCK_M=block, _BLOCK_N=block):
                    scores = streaming.get_score(q[:, :, :q_len], k, m, None, False)
                # Every real query contributes 1 / k_len to each key.
                expected = torch.full_like(scores, q_len / k_len)
                torch.testing.assert_close(scores, expected)

    def test_unpadded_normalizers(self):
        generator = torch.Generator(device="cuda").manual_seed(123)
        q = torch.randn(
            (1, 2, 65, 64), device="cuda", dtype=torch.float16, generator=generator
        )
        k = torch.randn(
            (1, 2, 128, 64), device="cuda", dtype=q.dtype, generator=generator
        )
        logits = q.float() @ k.float().transpose(-2, -1) / math.sqrt(q.size(-1))
        m = torch.logsumexp(logits, dim=-1) * math.log2(math.e)
        expected = logits.softmax(dim=-1).sum(dim=-2)
        scores = self.streaming.get_score(q, k, m, None, False)
        torch.testing.assert_close(scores.float(), expected, rtol=2e-3, atol=1e-4)

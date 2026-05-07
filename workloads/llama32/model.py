#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
TTSIM workload: Llama 3.2 family (8B, 70B).
Architecture features: GQA, SwiGLU FFN, RoPE (theta=500000), RMSNorm, no bias.
"""
import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import ttsim.front.functional.op as F
import ttsim.front.functional.sim_nn as SimNN


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8
    vocab_size: int = 128256
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    max_batch_size: int = 2
    max_seq_len: int = 8192


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(SimNN.Module):
    def __init__(self, objname: str, dim: int, eps: float = 1e-5):
        super().__init__()
        self.name = objname
        self.eps = eps
        self.weight = F._from_shape(f"{self.name}_weight", shape=[dim], is_param=True)
        self.mulopx2 = F.Mul(f"{self.name}_mulopx2")
        self.meanop = F.Mean(f"{self.name}_meanop", dim=-1)
        self.sqrtop = F.Sqrt(f"{self.name}_sqrtop")
        self.reciprocalop = F.Reciprocal(f"{self.name}_reciprocalop")
        self.mulop = F.Mul(f"{self.name}_mulop")
        super().link_op2module()

    def _norm(self, x):
        x2 = self.mulopx2(x, x)
        mu = self.meanop(x2).unsqueeze(-1)
        eps_tensor = F._from_shape(f"{self.name}_eps", shape=mu.shape)
        return x * self.reciprocalop(self.sqrtop(mu + eps_tensor))

    def __call__(self, x):
        return self.mulop(self._norm(x), self.weight)


# ---------------------------------------------------------------------------
# RoPE (theta = 500000 for Llama 3.2)
# ---------------------------------------------------------------------------
class PrecomputeFreqs(SimNN.Module):
    def __init__(self, objname, head_dim: int, max_seq_len: int, theta: float = 500000.0):
        super().__init__()
        self.name = objname
        freqs_t = 1.0 / (theta ** (np.arange(0, head_dim, 2)[: (head_dim // 2)] / head_dim))
        t_t = np.arange(max_seq_len * 2)
        self.freqs = F._from_shape("freqs", shape=[1, len(freqs_t)])
        self.t = F._from_shape("t", shape=[len(t_t), 1])
        self.matmulop = F.MatMul("matmul_freqs")
        super().link_op2module()

    def __call__(self):
        matmulout = self.matmulop(self.t, self.freqs)
        freqs = matmulout[0:1, :]
        freqs_shape = freqs.shape
        freqs = F._from_shape("freqs_cis", [*freqs_shape, 2])
        return freqs


def _reshape_for_broadcast(freqs_cis, x):
    ndim = len(x.shape)
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == [x.shape[1], x.shape[-2], x.shape[-1]]
    shape = [d if i == 1 or i == ndim - 2 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def _apply_rotary_emb(xq, xk, freqs_cis):
    xqr = xq.reshape(*xq.shape[:-1], -1, 2)
    xkr = xk.reshape(*xk.shape[:-1], -1, 2)
    freqs_cis = _reshape_for_broadcast(freqs_cis, xqr)
    xq_out = (xqr * freqs_cis).flatten(3)
    xk_out = (xkr * freqs_cis).flatten(3)
    return xq_out, xk_out


# ---------------------------------------------------------------------------
# Grouped Query Attention with RoPE
# ---------------------------------------------------------------------------
def _repeat_kv(x, n_rep):
    """repeat_interleave(x, dim=2, repeats=n_rep) — GQA expansion."""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    x = x.unsqueeze(3)
    x = x.repeat(1, 1, 1, n_rep, 1)
    return x.reshape(bs, slen, n_kv_heads * n_rep, head_dim)


class Attention(SimNN.Module):
    def __init__(self, objname: str, args: ModelArgs):
        super().__init__()
        self.name = objname
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = F.Linear(f"{self.name}_wq", args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = F.Linear(f"{self.name}_wk", args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = F.Linear(f"{self.name}_wv", args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = F.Linear(f"{self.name}_wo", args.n_heads * self.head_dim, args.dim, bias=False)

        self._cache_k = F._from_shape(
            f"{self.name}_cache_k",
            [args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim],
        )
        self._cache_v = F._from_shape(
            f"{self.name}_cache_v",
            [args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim],
        )
        self.matmul_scores = F.MatMul(f"{self.name}_matmul_scores")
        self.softmaxop = F.Softmax(f"{self.name}_softmax", dim=-1)
        self.matmul_out = F.MatMul(f"{self.name}_matmul_out")
        super().link_op2module()

    def __call__(self, x, freqs_cis, mask=None):
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        xq, xk = _apply_rotary_emb(xq, xk, freqs_cis)

        # GQA: repeat KV heads
        keys = _repeat_kv(xk, self.n_rep)
        values = _repeat_kv(xv, self.n_rep)

        # attention
        xq = xq.transpose(1, 2)  # [bs, n_heads, seqlen, head_dim]
        keys = keys.transpose(1, 2)  # [bs, n_heads, seqlen, head_dim]
        values = values.transpose(1, 2)

        scores = self.matmul_scores(xq, keys.transpose(2, 3))
        scores = scores / F._from_data(
            f"{self.name}_divfactor",
            np.full(scores.shape, math.sqrt(self.head_dim)),
        )
        if mask is not None:
            scores = scores + mask
        scores = self.softmaxop(scores)
        output = self.matmul_out(scores, values)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward: SiLU(x @ W1) * (x @ W3) @ W2
#   SiLU(x) = x * sigmoid(x)
# ---------------------------------------------------------------------------
class SwiGLU(SimNN.Module):
    def __init__(self, objname: str, dim: int, hidden_dim: int):
        super().__init__()
        self.name = objname
        self.w1 = F.Linear(f"{self.name}_w1", dim, hidden_dim, bias=False)
        self.w2 = F.Linear(f"{self.name}_w2", hidden_dim, dim, bias=False)
        self.w3 = F.Linear(f"{self.name}_w3", dim, hidden_dim, bias=False)
        self.sigmoid = F.Sigmoid(f"{self.name}_sigmoid")
        self.mul_gate = F.Mul(f"{self.name}_mul_gate")
        self.mul_gate2 = F.Mul(f"{self.name}_mul_gate2")
        super().link_op2module()

    def __call__(self, x):
        # SwiGLU: w2(SiLU(w1(x)) * w3(x))
        # SiLU(x) = x * sigmoid(x)
        gate = self.w1(x)
        gate_sig = self.sigmoid(gate)
        gate_silu = self.mul_gate(gate, gate_sig)
        up = self.w3(x)
        gated = self.mul_gate2(gate_silu, up)
        return self.w2(gated)


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------
class TransformerBlock(SimNN.Module):
    def __init__(self, objname: str, layer_id: int, args: ModelArgs):
        super().__init__()
        self.name = objname
        self.layer_id = layer_id
        self.head_dim = args.dim // args.n_heads

        # FFN hidden dim: 8/3 * dim → rounded, with optional multiplier
        ffn_hidden = 4 * args.dim
        ffn_hidden = int(2 * ffn_hidden / 3)
        if args.ffn_dim_multiplier is not None:
            ffn_hidden = int(args.ffn_dim_multiplier * ffn_hidden)
        ffn_hidden = args.multiple_of * ((ffn_hidden + args.multiple_of - 1) // args.multiple_of)

        self.attention_norm = RMSNorm(f"{self.name}_attn_norm", args.dim, eps=args.norm_eps)
        self.attention = Attention(f"{self.name}_attn", args)
        self.ffn_norm = RMSNorm(f"{self.name}_ffn_norm", args.dim, eps=args.norm_eps)
        self.ffn = SwiGLU(f"{self.name}_ffn", args.dim, ffn_hidden)
        super().link_op2module()

    def __call__(self, x, freqs_cis, mask=None):
        h = x + self.attention(self.attention_norm(x), freqs_cis, mask)
        out = h + self.ffn(self.ffn_norm(h))
        return out


# ---------------------------------------------------------------------------
# Llama 3.2 Transformer
# ---------------------------------------------------------------------------
class Transformer(SimNN.Module):
    def __init__(self, name: str, cfg: dict):
        super().__init__()
        self.name = name
        self.params = ModelArgs(**{k: v for k, v in cfg.items() if k in ModelArgs.__dataclass_fields__})
        self.bs = cfg.get("bs", 1)
        self.seq_len = cfg.get("seq_len", 1)

        self.tok_embeddings = F.Embedding(
            f"{self.name}_tok_emb",
            self.params.vocab_size,
            self.params.dim,
        )
        self.layers = SimNN.ModuleList([
            TransformerBlock(f"{self.name}_layer_{i}", i, self.params)
            for i in range(self.params.n_layers)
        ])
        self.norm = RMSNorm(f"{self.name}_norm", self.params.dim, eps=self.params.norm_eps)
        self.output = F.Linear(
            f"{self.name}_output",
            self.params.dim,
            self.params.vocab_size,
            bias=False,
        )
        # RoPE
        precompute = PrecomputeFreqs(
            f"{self.name}_precompute",
            self.params.dim // self.params.n_heads,
            self.params.max_seq_len,
            theta=self.params.rope_theta,
        )
        self.freqs_cis = precompute()
        super().link_op2module()

    def create_input_tensors(self):
        self.input_tensors = {
            "x_in": F._from_shape("input_tokens", [self.bs, self.seq_len]),
        }

    def analytical_param_count(self):
        return 0

    def get_forward_graph(self):
        return super()._get_forward_graph(self.input_tensors)

    def __call__(self, tokens=None):
        tokens = self.input_tensors["x_in"] if tokens is None else tokens
        _bsz, seqlen = tokens.shape

        h = self.tok_embeddings(tokens)
        self.freqs_cis.set_module(self)
        freqs_cis = self.freqs_cis

        mask = None
        if seqlen > 1:
            raise NotImplementedError("prefill (seq_len > 1) not implemented yet")

        for layer in self.layers:
            h = layer(h, freqs_cis, mask)
        h = self.norm(h)
        return self.output(h)

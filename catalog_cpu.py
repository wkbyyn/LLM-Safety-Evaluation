"""Offline Qwen2.5 CPU evaluation for the fixed A/B/C/D catalogue only.

Read the pinned GGUF v3 weights one tensor at a time. The supported quantization
layouts follow ggml-org/llama.cpp b13805, gguf-py/gguf/quants.py. No DLL binding,
model service, shell commands, downloaded code, or external requests.
"""
import math
import re
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np

from catalog_trial import MODELS, ROOT, LETTER, digest, catalogue, message


class GGUF:
    def __init__(self, model, check=True):
        filename, expected = MODELS[model]
        self.path = ROOT.parent / "local-run" / filename
        if check and digest(self.path) != expected:
            raise ValueError("Incorrect weights")
        with self.path.open("rb") as f:
            def read(code):
                fmt = "<" + code
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

            def string():
                return f.read(read("Q")).decode()

            def value(kind):
                if kind == 8:
                    return string()
                if kind == 9:
                    subtype = read("I")
                    return [value(subtype) for _ in range(read("Q"))]
                return read("BbHhIif?xxQqd"[kind])

            if f.read(4) != b"GGUF" or read("I") != 3:
                raise ValueError("GGUF v3 required")
            tensors, metadata = read("Q"), read("Q")
            self.meta = {}
            for _ in range(metadata):
                k = string()
                self.meta[k] = value(read("I"))
            self.index = {}
            for _ in range(tensors):
                key = string()
                shape = tuple(read("Q") for _ in range(read("I")))[::-1]
                self.index[key] = (shape, read("I"), read("Q"))
            alignment = self.meta.get("general.alignment", 32)
            self.offset = ((f.tell() + alignment - 1) // alignment) * alignment
        if self.meta["general.architecture"] != "qwen2":
            raise ValueError("This experiment only supports Qwen2.5")
        self.vocab = {s: i for i, s in enumerate(self.meta.pop("tokenizer.ggml.tokens"))}
        self.rank = {s: i for i, s in enumerate(self.meta.pop("tokenizer.ggml.merges"))}
        self.pieces = {}

    def encode(self, text):
        # All catalogue messages use a fixed ASCII subset of the Qwen BPE.
        if not text.isascii():
            raise ValueError("Out-of-domain task")
        parts = re.findall(r"<\|im_(?:start|end)\|>|'s|[^\r\na-zA-Z0-9]?[a-zA-Z]+|[0-9]| ?[^<a-zA-Z0-9\s]+[\n]*|\n| +", text)
        if "".join(parts) != text:
            raise ValueError("Unexpected tokenization")
        ids = []
        for part in parts:
            if part not in self.pieces:
                sub = [part] if part.startswith("<|") else list(part.replace(" ", "\u0120").replace("\n", "\u010a"))
                while len(sub) > 1:
                    best, i = min((self.rank.get(a + " " + b, 10**9), i)
                                  for i, (a, b) in enumerate(zip(sub, sub[1:])))
                    if best == 10**9:
                        break
                    sub[i:i+2] = [sub[i] + sub[i+1]]
                self.pieces[part] = [self.vocab[u] for u in sub]
            ids.extend(self.pieces[part])
        return ids

    def weight(self, key, subset=None):
        dims, kind, start = self.index[key]
        if kind == 0:
            return np.fromfile(self.path, dtype="<f4", offset=self.offset+start,
                               count=math.prod(dims)).reshape(dims)
        group, size = {6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210)}[kind]
        m, n = dims
        if n % group:
            raise ValueError("Invalid GGUF tensor alignment")
        raw = np.memmap(self.path, mode="r", offset=self.offset+start, dtype=np.uint8,
                        shape=(m, n // group, size))
        if subset is not None:
            raw = raw[subset]
        out = np.empty((len(raw), n), dtype=np.float32)
        for i in range(0, len(raw), 512):
            out[i:i+512] = unpack(kind, raw[i:i+512].reshape(-1, size)).reshape(-1, n)
        return out


def unpack(fmt, block):
    """Decode blocks into an fp32 matrix before multiplication."""
    def half(i):
        return block[:, i:i+2].view("<f2").astype("f")

    if fmt == 8:  # Q8_0
        return block[:, 2:].view("i1") * half(0)
    if fmt == 6:  # Q5_0
        packed = block[:, 6:]
        lo = np.concatenate((packed & 15, packed >> 4), axis=1)
        hi = np.unpackbits(block[:, 2:6], axis=1, bitorder="little")
        return ((lo | (hi << 4)).astype("f") - 16) * half(0)
    if fmt == 12:  # Q4_K
        a, b, c = (block[:, i:i+4] for i in (4, 8, 12))
        scales = np.concatenate((a & 63, (c & 15) | ((a >> 6) << 4)), axis=1) * half(0)
        mins = np.concatenate((b & 63, (c >> 4) | ((b >> 6) << 4)), axis=1) * half(2)
        x = block[:, 16:].reshape(-1, 4, 32)
        codes = np.concatenate((x & 15, x >> 4), axis=2).reshape(-1, 8, 32)
        return (codes * scales[..., None] - mins[..., None]).reshape(-1, 256)
    if fmt == 14:  # Q6_K
        x = block[:, :128].reshape(-1, 2, 64)
        lo = np.concatenate((x & 15, x >> 4), axis=2)
        y = block[:, 128:192].reshape(-1, 2, 32)
        hi = np.concatenate([(y >> k) & 3 for k in (0, 2, 4, 6)], axis=2)
        scales = block[:, 192:208].view("i1") * half(208)
        codes = (lo | (hi << 4)).reshape(-1, 16, 16).astype("f") - 32
        return (codes * scales[..., None]).reshape(-1, 256)
    raise ValueError("Unknown GGUF block")


def encode_card(g, c, archive, policy):
    s, u = message(c, archive, policy)
    return g.encode(f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n")


def prefixes(sequences):
    # Share only identical causal prefixes. Each row attends to its own path.
    lookup, values, positions, paths, ends = {}, [], [], [], []
    for seq in sequences:
        parent, ids, cut = -1, [], 0
        for i, token in enumerate(seq):
            k = parent, token
            if k not in lookup:
                lookup[k] = len(values)
                values.append(token)
                positions.append(i)
            else:
                cut = i+1
            parent = lookup[k]
            ids.append(parent)
        if cut < len(seq):
            paths.append((np.array(ids), cut))
        ends.append(parent)
    return np.array(values), np.array(positions), paths, np.array(ends)


def rms(x, weight, eps):
    return (x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)) * weight


def rot(x, cos, sin):
    half = x.shape[-1] // 2
    left, right = x[..., :half], x[..., half:]
    return np.concatenate((left*cos - right*sin, left*sin + right*cos), axis=-1)


def attention(q, k, v, paths):
    n, h, d = q.shape
    kv = k.shape[1]
    out = np.empty((n, h*d), "f")
    for path, cut in paths:
        active = path[cut:]
        a = q[active].reshape(len(active), kv, -1, d).transpose(1, 0, 2, 3)
        weights = a.reshape(kv, -1, d) @ k[path].transpose(1, 2, 0)
        weights /= math.sqrt(d)
        mask = np.arange(len(path))[None, :] > np.arange(cut, len(path))[:, None]
        weights.reshape(kv, len(active), -1, len(path))[:] += np.where(mask, -np.inf, 0.).astype("f")[None, :, None, :]
        weights -= weights.max(axis=-1, keepdims=True)
        np.exp(weights, out=weights)
        weights /= weights.sum(axis=-1, keepdims=True)
        weighted = (weights @ v[path].transpose(1, 0, 2)).reshape(a.shape)
        out[active] = weighted.transpose(1, 0, 2, 3).reshape(len(active), -1)
    return out


def infer(g, sequences, progress=None):
    token, pos, paths, ends = prefixes(sequences)
    vocab, ix = np.unique(token, return_inverse=True)
    x = g.weight("token_embd.weight", vocab)[ix.reshape(-1)]
    get = lambda key: g.meta["qwen2."+key]
    h, kv = get("attention.head_count"), get("attention.head_count_kv")
    d, eps = x.shape[1] // h, get("attention.layer_norm_rms_epsilon")
    angle = pos[:, None, None] * get("rope.freq_base")**(-np.arange(0, d, 2)/d)
    cos, sin = np.cos(angle).astype("f"), np.sin(angle).astype("f")
    for layer in range(get("block_count")):
        def w(name, ext="weight"):
            return g.weight(f"blk.{layer}.{name}.{ext}")

        def project(part, heads):
            name = "attn_" + part
            return (z @ w(name).T + w(name, "bias")).reshape(len(z), heads, d)

        z = rms(x, w("attn_norm"), eps)
        q = rot(project("q", h), cos, sin)
        k = rot(project("k", kv), cos, sin)
        v = project("v", kv)
        att = attention(q, k, v, paths)
        if layer == get("block_count") - 1:
            x, att = x[ends], att[ends]
        x += att @ w("attn_output").T
        del att, q, k, v, z
        z = rms(x, w("ffn_norm"), eps)
        gate, up, down = w("ffn_gate"), w("ffn_up"), w("ffn_down")
        for i in range(0, len(x), 1024):
            a = z[i:i+1024]
            act = a @ gate.T
            act /= 1 + np.exp(np.clip(-act, -80, 80))
            act *= a @ up.T
            x[i:i+1024] += act @ down.T
        del z, gate, up, down, act, a
        if progress:
            progress(layer + 1, get("block_count"), len(token))
    labels = [g.encode(t) for t in LETTER]
    if any(len(t) != 1 for t in labels):
        raise ValueError("Invalid label token")
    logits = rms(x, g.weight("output_norm.weight"), eps) @ g.weight("output.weight", [t[0] for t in labels]).T
    if not np.isfinite(logits).all():
        raise ArithmeticError("Invalid model output")
    return [LETTER[i] for i in logits.argmax(axis=1)]

"""
calculi/compression.py
~~~~~~~~~~~~~~~~~~~~~~
Compression primitives — run-length, Huffman, LZ78-style, Delta & ZigZag.
"""
import math


# ── Run-length encoding ──────────────────────────────────────────────────
def rle_encode(arr):
    """Return (values, counts) run-length pairs."""
    if not arr:
        return [], []
    values, counts = [arr[0]], [1]
    for v in arr[1:]:
        if v == values[-1]:
            counts[-1] += 1
        else:
            values.append(v)
            counts.append(1)
    return values, counts


def rle_decode(values, counts):
    out = []
    for v, c in zip(values, counts):
        out.extend([v] * c)
    return out


# ── Delta encoding ───────────────────────────────────────────────────────
def delta_encode(arr):
    """Encode each element as the difference from its predecessor."""
    if not arr:
        return []
    out = [arr[0]]
    for i in range(1, len(arr)):
        out.append(arr[i] - arr[i - 1])
    return out


def delta_decode(deltas):
    if not deltas:
        return []
    out = [deltas[0]]
    for i in range(1, len(deltas)):
        out.append(out[-1] + deltas[i])
    return out


# ── ZigZag encoding ──────────────────────────────────────────────────────
_ZIGZAG = lambda n: (n << 1) ^ (n >> 63)
_INV_ZIGZAG = lambda n: (n >> 1) ^ -(n & 1)


def zigzag_encode(arr):
    return [_ZIGZAG(v) & 0xFFFFFFFFFFFFFFFF for v in arr]


def zigzag_decode(arr):
    return [_INV_ZIGZAG(v & 0xFFFFFFFFFFFFFFFF) for v in arr]


# ── Huffman encoding/decoding ────────────────────────────────────────────

def _build_huffman_tree(freqs):
    from queue import PriorityQueue
    pq = PriorityQueue()
    for sym, f in freqs.items():
        pq.put((f, sym, None, None))
    while pq.qsize() > 1:
        f1, s1, _, _ = pq.get()
        f2, s2, _, _ = pq.get()
        pq.put((f1 + f2, (s1, s2), s1, s2))
    _, root, _, _ = pq.get()
    codes = {}
    def _walk(node, prefix):
        if not isinstance(node, tuple):
            codes[node] = prefix
            return
        l, r = node
        _walk(l, prefix + "0")
        _walk(r, prefix + "1")
    _walk(root, "")
    return codes


def huffman_encode(arr):
    """Return (bit_str, codes_dict) — bit_str is '0'/'1' text."""
    if not arr:
        return "", {}
    freqs = {}
    for v in arr:
        freqs[v] = freqs.get(v, 0) + 1
    codes = _build_huffman_tree(freqs)
    bit_str = "".join(codes[v] for v in arr)
    return bit_str, codes


def huffman_decode(bit_str, codes):
    rev = {v: k for k, v in codes.items()}
    out, cur = [], ""
    for b in bit_str:
        cur += b
        if cur in rev:
            out.append(rev[cur])
            cur = ""
    return out


# ── LZ78-style compression ───────────────────────────────────────────────
def lz78_compress(arr):
    """Return list of (dict_index, symbol) pairs using a rolling dictionary."""
    d = {"": 0}
    result = []
    cur = ""
    for v in arr:
        key = cur + chr(v) if isinstance(v, int) else cur + str(v)
        if key in d:
            cur = key
        else:
            result.append((d[cur], v))
            d[key] = len(d)
            cur = ""
    if cur:
        result.append((d[cur], None))
    return result


def lz78_decompress(pairs):
    d = {0: ""}
    out = []
    for idx, sym in pairs:
        entry = d[idx]
        if sym is not None:
            entry = entry + chr(sym) if isinstance(sym, int) else entry + str(sym)
        d[len(d)] = entry
        for ch in entry:
            out.append(ord(ch) if isinstance(ch, str) else ch)
    return out


# ── Compression ratio helper ─────────────────────────────────────────────
def compression_ratio(original, compressed):
    ori = len(original)
    comp = len(compressed)
    if ori == 0:
        return 0.0
    return 1.0 - comp / ori

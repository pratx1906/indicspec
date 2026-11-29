"""Successor table for the byte-completion drafter (D-034), from plain text and the target's
tokenizer.

For every order-2 context (a, b) seen at least ``min_count`` times and every order-1 context b in
the tokenised text, keep the most frequent next token and its empirical probability. No model
outputs are used: only the tokenizer and text in the target languages (pilot-split prompt texts by
default, never report items).

Output (.npz): ``vocab`` (int), ``k2`` (sorted int64 keys a * vocab + b), ``n2``/``p2`` (next token
and probability per key), ``n1``/``p1`` (dense per-token next token and probability; p1 = 0 if
unseen).

Usage: python -m indicspec.drafters.bytecomp_table --model qwen3-4b Writes
results/tables/bytecomp_<model>.npz."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def pilot_texts(split: str = "pilot") -> list[str]:
    out: list[str] = []
    for f in sorted((REPO / "data/bench").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") == split and r.get("messages"):
                out += [m["content"] for m in r["messages"]]
    return out


def build(
    seqs: Iterable[list[int]], vocab: int, min_count: int = 2, alpha: float = 0.0
) -> dict[str, np.ndarray]:
    """Most frequent successor per context; p = n_top / (n_total + alpha) (alpha 0: B1, D-034)."""
    uni: dict[int, Counter[int]] = defaultdict(Counter)
    bi: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    for ids in seqs:
        for i in range(1, len(ids)):
            uni[ids[i - 1]][ids[i]] += 1
            if i >= 2:
                bi[(ids[i - 2], ids[i - 1])][ids[i]] += 1
    n1 = np.zeros(vocab, dtype=np.int64)
    p1 = np.zeros(vocab, dtype=np.float32)
    for b, c in uni.items():
        if 0 <= b < vocab:
            t, n = c.most_common(1)[0]
            n1[b], p1[b] = t, n / (sum(c.values()) + alpha)
    keys, nxt, prob = [], [], []
    for (a, b), c in bi.items():
        tot = sum(c.values())
        if tot >= min_count and 0 <= a < vocab and 0 <= b < vocab:
            t, n = c.most_common(1)[0]
            keys.append(a * vocab + b)
            nxt.append(t)
            prob.append(n / (tot + alpha))
    order = np.argsort(np.asarray(keys, dtype=np.int64))
    return {
        "vocab": np.asarray(vocab),
        "k2": np.asarray(keys, dtype=np.int64)[order],
        "n2": np.asarray(nxt, dtype=np.int64)[order],
        "p2": np.asarray(prob, dtype=np.float32)[order],
        "n1": n1,
        "p1": p1,
    }


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Deterministic .npz (fixed zip timestamps), so a rebuilt table is byte-identical."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def chain(table: dict[str, np.ndarray], a: int, b: int, k: int) -> tuple[list[int], list[float]]:
    """Reference (CPU) successor chain; the engine plug-in implements the same lookup on the GPU."""
    vocab = int(table["vocab"])
    out, conf = [], []
    for _ in range(k):
        key = a * vocab + b
        i = int(np.searchsorted(table["k2"], key))
        if i < table["k2"].size and table["k2"][i] == key:
            t, p = int(table["n2"][i]), float(table["p2"][i])
        elif 0 <= b < vocab and table["p1"][b] > 0:
            t, p = int(table["n1"][b]), float(table["p1"][b])
        else:
            break
        out.append(t)
        conf.append(p)
        a, b = b, t
    return out, conf


def main(argv: list[str] | None = None) -> int:
    import yaml
    from tokenizers import Tokenizer

    from indicspec.hub import local_snapshot

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b", help="key in configs/models.yaml targets")
    ap.add_argument("--path", default=None, help="model dir (overrides --model lookup)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.0, help="smoothing (B2: 2)")
    a = ap.parse_args(argv)
    if a.path:
        mdir = Path(a.path)
    else:
        models = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))
        t = models["targets"][a.model]
        mdir = local_snapshot(t["repo"], t["revision"])
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    vocab = int(cfg.get("vocab_size") or cfg.get("text_config", {}).get("vocab_size"))
    vocab = max(vocab, tok.get_vocab_size())
    texts = pilot_texts()
    seqs = [tok.encode(x, add_special_tokens=False).ids for x in texts]
    table = build(seqs, vocab, a.min_count, a.alpha)
    suffix = f"_a{a.alpha:g}" if a.alpha else ""
    dst = REPO / "results/tables" / f"bytecomp_{a.name or a.model}{suffix}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_npz(dst, table)
    print(f"{len(texts)} texts, {table['k2'].size} order-2 contexts, vocab {vocab} -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

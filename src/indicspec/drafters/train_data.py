"""D-035: prompt sets for training draft heads, disjoint from IndicSpec-Bench.

Two sets with the same number of conversations:

- ``hind``: Indian-language-weighted (Tamil, Telugu, Kannada, Malayalam 2,750 each; Hindi 1,000;
  English 4,000).
- ``hen``: English only (the same 4,000 English conversations plus 12,000 more), the matched
  control.

Sources (pinned revisions): Aya Dataset (human-written chat), UltraChat-200k (English questions;
also asked with "Answer in <language>." to obtain Indian-language answers on varied topics),
IndicGenBench FLORES-IN *dev* (translation), IndicGenBench XQuAD-IN (QA; passages also used for
summarisation), and long Aya answers as summarisation passages (and English Aya answers as
translation sources). Prompt templates are the bench's (``data_sources.yaml``).

Leakage guard: any candidate that shares a 60-character window (after NFC and whitespace
normalisation) with any IndicSpec-Bench row of any split is dropped and counted.

Output: ``data/train/d035/{hind,hen}.jsonl`` rows ``{"id", "lang", "task", "messages"}`` (user turn
only; answers come from the target via ``speculators regenerate-responses``) and ``manifest.json``.

    python -m indicspec.drafters.train_data
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

from indicspec.data.build import DEFAULT_BENCH, DEFAULT_CONFIG, REPO_ROOT, nfc, normalize_ws

OUT = REPO_ROOT / "data" / "train" / "d035"
WINDOW = 60
SEED = 20261130

SOURCES = {
    "aya": ("CohereLabs/aya_dataset", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a"),
    "xquad": ("google/IndicGenBench_xquad_in", "32026f0bcb0eed9aea0418694448c143c98acb0a"),
    "flores": ("google/IndicGenBench_flores_in", "f8650438298df086750ff4973661bb58a201a5ee"),
}
AYA_CODE = {"en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal"}
ULTRACHAT_FILES = [
    "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
    "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
]

# Per-language quotas (conversations). "uc_in" = UltraChat question answered in that language.
DRAV = {"aya": 900, "en2xx": 450, "en2xx_aya": 400, "xx2en": 150, "qa": 250, "summ": 250}
QUOTA = {
    "ta": (2750, DRAV),
    "te": (2750, DRAV),
    "kn": (2750, DRAV),
    "ml": (2750, DRAV),
    "hi": (1000, {"aya": 300, "en2xx": 200, "en2xx_aya": 150, "xx2en": 50, "qa": 100, "summ": 100}),
    "en": (4000, {"aya": 600, "qa": 300, "summ": 300}),
}
HEN_TOTAL = 16000


def norm(text: str) -> str:
    return normalize_ws(nfc(text))


def windows(text: str, step: int = 1) -> Iterator[int]:
    t = norm(text)
    if len(t) < WINDOW:
        if t:
            yield hash(t)
        return
    for i in range(0, len(t) - WINDOW + 1, step):
        yield hash(t[i : i + WINDOW])


class BenchGuard:
    """Set of hashed 60-character windows of every bench row (all splits)."""

    def __init__(self, bench_dir: Path) -> None:
        self.h: set[int] = set()
        self.rows = 0
        for p in sorted(bench_dir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                for m in row.get("messages", []):
                    self.h.update(windows(m["content"]))
                self.rows += 1

    def leaks(self, *texts: str) -> bool:
        return any(w in self.h for t in texts for w in windows(t, step=7))


def fetch(key: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    repo, rev = SOURCES[key]
    local = REPO_ROOT / "data" / "raw" / repo.replace("/", "__")
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev, local_dir=local))


def examples(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["examples"] if isinstance(data, dict) else data)


def candidates(cfg: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(lang, task) -> candidate rows {id, text_parts, prompt}, before the guard."""
    import pyarrow.parquet as pq

    names = cfg["language_names"]
    tpl = {k: v["template"] for k, v in cfg["tasks"].items()}
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def add(lang: str, task: str, cid: str, prompt: str, parts: Iterable[str]) -> None:
        out.setdefault((lang, task), []).append(
            {"id": cid, "prompt": nfc(prompt).strip(), "parts": [p for p in parts if p]}
        )

    aya = pq.read_table(fetch("aya", "data/train-00000-of-00001.parquet")).to_pylist()
    for i, r in enumerate(aya):
        for lang, code in AYA_CODE.items():
            if r["language_code"] != code:
                continue
            q, a = str(r["inputs"] or ""), str(r["targets"] or "")
            if 10 <= len(q) <= 2000:
                add(lang, "aya", f"aya-{i}", q, [q])
            if 600 <= len(a) <= 3000:  # long human-written answers become summarisation passages
                p = tpl["summarisation"].format(lang_name=names[lang], passage=a)
                add(lang, "summ", f"aya-summ-{i}", p, [a])
            if lang == "en" and 100 <= len(a) <= 700:  # English answers as translation sources
                for xx in ("hi", "ta", "te", "kn", "ml"):
                    p = tpl["translation"].format(
                        src_name=names["en"], tgt_name=names[xx], src_text=a
                    )
                    add(xx, "en2xx_aya", f"aya-tr-{i}-{xx}", p, [a])

    uc: list[str] = []
    for f in ULTRACHAT_FILES:
        uc += [str(x) for x in pq.read_table(fetch("ultrachat", f), columns=["prompt"])["prompt"]]
    for i, q in enumerate(uc):
        if not 20 <= len(q) <= 1500:
            continue
        add("en", "uc", f"uc-{i}", q, [q])
        for lang in ("hi", "ta", "te", "kn", "ml"):
            add(lang, "uc_in", f"uc-{i}-{lang}", f"{q}\n\nAnswer in {names[lang]}.", [q])

    for lang in ("hi", "ta", "te", "kn", "ml"):
        for d, task in (
            (f"flores_en_{lang}_dev.json", "en2xx"),
            (f"flores_{lang}_en_dev.json", "xx2en"),
        ):
            for i, ex in enumerate(examples(fetch("flores", d))):
                src_l, tgt_l = ("en", lang) if task == "en2xx" else (lang, "en")
                p = tpl["translation"].format(
                    src_name=names[src_l], tgt_name=names[tgt_l], src_text=ex["source"]
                )
                add(lang, task, f"flores-{task}-{lang}-{i}", p, [ex["source"], ex["target"]])

    for lang in names:
        seen_ctx: set[str] = set()
        for split in ("train", "dev", "test"):
            for ex in examples(fetch("xquad", f"xquad_{lang}_{split}.json")):
                p = tpl["qa"].format(
                    lang_name=names[lang], context=ex["context"], question=ex["question"]
                )
                add(lang, "qa", f"xquad-{lang}-{ex['id']}", p, [ex["context"], ex["question"]])
                if ex["context"] not in seen_ctx:
                    seen_ctx.add(ex["context"])
                    s = tpl["summarisation"].format(lang_name=names[lang], passage=ex["context"])
                    add(lang, "summ", f"xquad-summ-{lang}-{len(seen_ctx)}", s, [ex["context"]])
    return out


def build(bench_dir: Path = DEFAULT_BENCH, out_dir: Path = OUT) -> dict[str, Any]:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    guard = BenchGuard(bench_dir)
    cands = candidates(cfg)
    rng = random.Random(SEED)
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    dropped: Counter[str] = Counter()
    for key, cand_rows in sorted(cands.items()):
        uniq = {r["prompt"]: r for r in cand_rows}  # exact-duplicate prompts
        keep = []
        for r in uniq.values():
            # content only: the bench's own instruction templates are shared by design
            if guard.leaks(*r["parts"]):
                dropped[f"{key[0]}/{key[1]}"] += 1
            else:
                keep.append(r)
        keep.sort(key=lambda r: r["id"])
        rng.shuffle(keep)
        pools[key] = keep

    def take(lang: str, task: str, n: int, used: set[str]) -> list[dict[str, Any]]:
        got = [r for r in pools.get((lang, task), []) if r["id"] not in used][:n]
        used.update(r["id"] for r in got)
        return [
            {
                "id": r["id"],
                "lang": lang,
                "task": task,
                "messages": [{"role": "user", "content": r["prompt"]}],
            }
            for r in got
        ]

    used: set[str] = set()
    hind: list[dict[str, Any]] = []
    for lang, (total, quota) in QUOTA.items():
        rows: list[dict[str, Any]] = []
        for task, n in quota.items():
            rows += take(lang, task, n, used)
        filler = "uc" if lang == "en" else "uc_in"
        rows += take(lang, filler, total - len(rows), used)
        if len(rows) != total:
            raise RuntimeError(f"{lang}: only {len(rows)} of {total} conversations available")
        hind += rows
    english = [r for r in hind if r["lang"] == "en"]
    extra = HEN_TOTAL - len(english)
    more = take("en", "aya", 1200, used)
    more += take("en", "uc", extra - len(more), used)
    hen = english + more
    if len(hen) != len(hind):
        raise RuntimeError(f"hen {len(hen)} != hind {len(hind)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("hind", hind), ("hen", hen)):
        rng.shuffle(rows)
        (out_dir / f"{name}.jsonl").write_bytes(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        )
    manifest = {
        "decision": "D-035",
        "seed": SEED,
        "window_chars": WINDOW,
        "bench_rows_guarded": guard.rows,
        "sources": {k: {"repo": r, "revision": v} for k, (r, v) in SOURCES.items()},
        "dropped_by_guard": dict(sorted(dropped.items())),
        "available_after_guard": {f"{k[0]}/{k[1]}": len(v) for k, v in sorted(pools.items())},
        "counts": {
            name: dict(sorted(Counter(f"{r['lang']}/{r['task']}" for r in rows).items()))
            for name, rows in (("hind", hind), ("hen", hen))
        },
    }
    (out_dir / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode())
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    m = build(out_dir=a.out)
    print(json.dumps({"dropped": m["dropped_by_guard"], "counts": m["counts"]}, indent=1))


if __name__ == "__main__":
    main()

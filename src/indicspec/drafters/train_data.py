"""D-035: audited prompt sets for training draft heads, disjoint from IndicSpec-Bench.

Version 2 (D-035 Amendment 1): 48,000 conversations per head plus about 10% spare per language,
so that the answer audit (``indicspec.drafters.train_audit``) can drop answers and still fill
each quota.

- ``hind``: Tamil, Telugu, Kannada, Malayalam 8,250 each; Hindi 3,000; English 12,000.
- ``hen``: English only (the same English conversations plus more), the matched control.

The first version's conversations (``hind.jsonl``/``hen.jsonl``, 16,000 each, already answered) are
kept as a subset when they pass the audit. Sources (pinned revisions, licence allow-list, no NC or
gated data): Aya Dataset, UltraChat-200k (also asked with "Answer in <language>."), IndicGenBench
FLORES-IN dev, XQuAD-IN and XorQA-IN, AI4Bharat IndicQA and IndicAlign (Anudesh, Wiki-Chat), Aya
Collection (translated tasks, no Dolly-derived subset), Wikipedia 20231101 passages. Prompt
templates are the bench's (``data_sources.yaml``).

Prompt audit: (a) any shared 60-character window with any bench row (any split) drops the candidate;
(b) duplicates by the normalised first 200 characters of the content; (c) in-language content must
have at least half of its letters in the language's script; (d) prompt length 10-4,000 characters.

Output ``data/train/d035/{hind,hen}_pool.jsonl`` (rows ``{"id", "lang", "task", "messages"}``, user
turn only) and ``manifest_v2.json`` (counts, drops by rule, sources and licences).

    python -m indicspec.drafters.train_data
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from indicspec.data.build import (
    DEFAULT_BENCH,
    DEFAULT_CONFIG,
    REPO_ROOT,
    lang_script_fraction,
    nfc,
    normalize_ws,
)

OUT = REPO_ROOT / "data" / "train" / "d035"
WINDOW = 60
SEED = 20261130
SPARE = 1.10
INDIC = ("hi", "ta", "te", "kn", "ml")

SOURCES = {  # key: (repo, revision, licence)
    "aya": ("CohereLabs/aya_dataset", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2", "apache-2.0"),
    "ultrachat": (
        "HuggingFaceH4/ultrachat_200k",
        "8049631c405ae6576f93f445c6b8166f76f5505a",
        "mit",
    ),
    "xquad": (
        "google/IndicGenBench_xquad_in",
        "32026f0bcb0eed9aea0418694448c143c98acb0a",
        "cc-by-sa-4.0",
    ),
    "flores": (
        "google/IndicGenBench_flores_in",
        "f8650438298df086750ff4973661bb58a201a5ee",
        "cc-by-sa-4.0",
    ),
    "xorqa": ("google/IndicGenBench_xorqa_in", "76b771d1c6c3fa90740900b9cb08f2e8b35d0af2", "mit"),
    "indicqa": ("ai4bharat/IndicQA", "d7e91454f5c8a85b82e2549453521a2b7a185c44", "cc-by-4.0"),
    "indicalign": (
        "ai4bharat/indic-align",
        "032b6a9070e7f85f1a38e0506419f4590a20455a",
        "cc-by-4.0",
    ),
    "ayacoll": (
        "CohereLabs/aya_collection_language_split",
        "a3af2fde4b4cb5b2775830b11244a1a20b5f004f",
        "apache-2.0",
    ),
    "wikipedia": (
        "wikimedia/wikipedia",
        "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "cc-by-sa-3.0",
    ),
}
AYA_CODE = {"en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal"}
FLORES200 = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
}
AYACOLL_DIR = {"hi": "hindi", "ta": "tamil", "te": "telugu", "kn": "kannada", "ml": "malayalam"}
SCRIPT_LANG = {
    "LATIN": "en",
    "DEVANAGARI": "hi",
    "TAMIL": "ta",
    "TELUGU": "te",
    "KANNADA": "kn",
    "MALAYALAM": "ml",
}
ULTRACHAT_FILES = [
    "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
    "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
    "data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet",
]
WIKICHAT_FILES = [
    f"indicalign-instruct/wiki_chat/wiki_chat_{i:04d}_of_0031.parquet" for i in range(3)
]

# Per-language task quotas (before the 10% spare); the filler task tops each language up.
DRAV = {  # sums to 8,000 of 8,250; the filler (UltraChat answered in the language) tops up
    "aya": 1500,
    "anudesh": 1200,
    "wikichat": 1000,
    "indicqa": 900,
    "summ_wiki": 600,
    "summ": 250,
    "xorqa": 250,
    "ayacoll": 700,
    "en2xx": 400,
    "en2xx_aya": 800,
    "xx2en": 150,
    "qa": 250,
}
QUOTA = {
    "ta": (8250, DRAV),
    "te": (8250, DRAV),
    "kn": (8250, DRAV),
    "ml": (8250, DRAV),
    "hi": (
        3000,
        {  # sums to 2,800 of 3,000
            "aya": 500,
            "anudesh": 500,
            "wikichat": 250,
            "indicqa": 300,
            "summ_wiki": 200,
            "summ": 100,
            "xorqa": 100,
            "ayacoll": 200,
            "en2xx": 200,
            "en2xx_aya": 300,
            "xx2en": 50,
            "qa": 100,
        },
    ),
    "en": (12000, {"aya": 1500, "anudesh": 2000, "wikichat": 2000, "qa": 214, "summ": 300}),
}
HEN_TOTAL = 48000
HEN_EXTRA = {"aya": 2400, "anudesh": 8000, "wikichat": 8000}  # then UltraChat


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

    repo, rev, _ = SOURCES[key]
    local = REPO_ROOT / "data" / "raw" / repo.replace("/", "__")
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev, local_dir=local))


def examples(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["examples"] if isinstance(data, dict) else data)


def dominant_script_lang(text: str) -> str | None:
    import unicodedata

    c: Counter[str] = Counter()
    for ch in text:
        if ch.isalpha():
            c[unicodedata.name(ch, "X").split()[0]] += 1
    if not c:
        return None
    return SCRIPT_LANG.get(c.most_common(1)[0][0])


def candidates(cfg: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(lang, task) -> candidate rows {id, prompt, parts, native}, before the audit.

    ``parts``: content checked by the leakage guard, most distinctive first (duplicate key);
    ``native``: content that must be in the language's script (None if the content is English).
    """
    import pyarrow.parquet as pq

    names = cfg["language_names"]
    tpl = {k: v["template"] for k, v in cfg["tasks"].items()}
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def add(
        lang: str, task: str, cid: str, prompt: str, parts: list[str], native: str | None
    ) -> None:
        out.setdefault((lang, task), []).append(
            {
                "id": cid,
                "prompt": nfc(prompt).strip(),
                "parts": [p for p in parts if p],
                "native": native,
            }
        )

    def summ(lang: str, passage: str) -> str:
        return str(tpl["summarisation"].format(lang_name=names[lang], passage=passage))

    def qa(lang: str, context: str, question: str) -> str:
        return str(tpl["qa"].format(lang_name=names[lang], context=context, question=question))

    def tr(src: str, tgt: str, text: str) -> str:
        return str(
            tpl["translation"].format(src_name=names[src], tgt_name=names[tgt], src_text=text)
        )

    # Aya Dataset (human-written): prompts; long answers as summarisation passages; English
    # answers as translation sources.
    aya = pq.read_table(fetch("aya", "data/train-00000-of-00001.parquet")).to_pylist()
    for i, r in enumerate(aya):
        for lang, code in AYA_CODE.items():
            if r["language_code"] != code:
                continue
            native = lang != "en"
            q, a = str(r["inputs"] or ""), str(r["targets"] or "")
            add(lang, "aya", f"aya-{i}", q, [q], q if native else None)
            if 600 <= len(a) <= 3000:
                add(lang, "summ", f"aya-summ-{i}", summ(lang, a), [a], a if native else None)
            if lang == "en" and 100 <= len(a) <= 700:
                for xx in INDIC:
                    add(xx, "en2xx_aya", f"aya-tr-{i}-{xx}", tr("en", xx, a), [a], None)

    # UltraChat (English questions), also asked for an answer in each Indian language.
    uc: list[str] = []
    for f in ULTRACHAT_FILES:
        uc += [str(x) for x in pq.read_table(fetch("ultrachat", f), columns=["prompt"])["prompt"]]
    for i, q in enumerate(uc):
        if not 20 <= len(q) <= 1500:
            continue
        add("en", "uc", f"uc-{i}", q, [q], None)
        for lang in INDIC:
            add(lang, "uc_in", f"uc-{i}-{lang}", f"{q}\n\nAnswer in {names[lang]}.", [q], None)

    # FLORES-IN dev (the bench uses devtest).
    for lang in INDIC:
        for d, task in (
            (f"flores_en_{lang}_dev.json", "en2xx"),
            (f"flores_{lang}_en_dev.json", "xx2en"),
        ):
            for i, ex in enumerate(examples(fetch("flores", d))):
                src_l, tgt_l = ("en", lang) if task == "en2xx" else (lang, "en")
                nat = ex["source"] if task == "xx2en" else None
                p = tr(src_l, tgt_l, ex["source"])
                add(lang, task, f"flores-{task}-{lang}-{i}", p, [ex["source"], ex["target"]], nat)

    # XQuAD-IN (QA; passages also summarised).
    for lang in names:
        seen_ctx: set[str] = set()
        nat_ok = lang != "en"
        for split in ("train", "dev", "test"):
            for ex in examples(fetch("xquad", f"xquad_{lang}_{split}.json")):
                c, q = ex["context"], ex["question"]
                cid = f"xquad-{lang}-{ex['id']}"
                add(lang, "qa", cid, qa(lang, c, q), [q, c], c if nat_ok else None)
                if c not in seen_ctx:
                    seen_ctx.add(c)
                    sid = f"xquad-summ-{lang}-{len(seen_ctx)}"
                    add(lang, "summ", sid, summ(lang, c), [c], c if nat_ok else None)

    # XorQA-IN: question in the language, English passage, answer in the language.
    for lang in INDIC:
        for split in ("train", "dev", "test"):
            try:
                xrows = examples(fetch("xorqa", f"xorqa_{lang}_{split}.json"))
            except Exception:  # not every language has every split
                continue
            for i, ex in enumerate(xrows):
                q = str(ex.get("question") or ex.get("query") or "")
                c = str(ex.get("context") or "")
                if q and c:
                    add(lang, "xorqa", f"xorqa-{lang}-{split}-{i}", qa(lang, c, q), [q, c], q)

    # IndicQA: native passages and questions; passages also summarised.
    for lang in INDIC:
        data = json.loads(fetch("indicqa", f"data/indicqa.{lang}.json").read_text("utf-8"))
        for ai, art in enumerate(data["data"]):
            for pi, para in enumerate(art["paragraphs"]):
                c = para["context"]
                add(lang, "summ_wiki", f"indicqa-summ-{lang}-{ai}-{pi}", summ(lang, c), [c], c)
                for qa_ in para["qas"]:
                    q = qa_["question"]
                    add(lang, "indicqa", f"indicqa-{lang}-{qa_['id']}", qa(lang, c, q), [q, c], c)

    # IndicAlign Anudesh: crowd-written prompts, language by dominant script.
    t = pq.read_table(fetch("indicalign", "indicalign-instruct/anudesh/anudesh1.parquet"))
    for rid, inter in zip(
        t.column("id").to_pylist(), t.column("interactions").to_pylist(), strict=True
    ):
        if not inter or not inter[0]:
            continue
        q = str(inter[0][0] or "").strip()
        lang_d = dominant_script_lang(q)
        if lang_d is not None:
            add(lang_d, "anudesh", f"anudesh-{rid}", q, [q], None if lang_d == "en" else q)

    # IndicAlign Wiki-Chat: first question of each conversation, per language column.
    for f in WIKICHAT_FILES:
        t = pq.read_table(fetch("indicalign", f))
        ids = t.column("doc_id").to_pylist()
        for lang, col in FLORES200.items():
            for did, conv in zip(ids, t.column(col).to_pylist(), strict=True):
                if conv and conv[0] and conv[0][0]:
                    q = str(conv[0][0]).strip()
                    nat2 = None if lang == "en" else q
                    add(lang, "wikichat", f"wikichat-{did}-{lang}", q, [q], nat2)

    # Aya Collection (translated tasks), validation split; no Dolly-derived subset.
    for lang, d in AYACOLL_DIR.items():
        path = fetch("ayacoll", f"{d}/validation-00000-of-00001.parquet")
        t = pq.read_table(path, columns=["id", "inputs", "dataset_name"])
        cols = [t.column(c).to_pylist() for c in ("id", "inputs", "dataset_name")]
        for rid, q, ds in zip(*cols, strict=True):
            if "dolly" in str(ds).lower():
                continue
            qs = str(q or "")
            add(lang, "ayacoll", f"ayacoll-{lang}-{rid}", qs, [qs], qs)

    # Wikipedia passages: the opening paragraphs of articles, summarised.
    wiki_files = {
        "hi": "20231101.hi/train-00000-of-00002.parquet",
        "ta": "20231101.ta/train-00000-of-00002.parquet",
        "te": "20231101.te/train-00000-of-00002.parquet",
        "kn": "20231101.kn/train-00000-of-00001.parquet",
        "ml": "20231101.ml/train-00000-of-00001.parquet",
    }
    for lang, f in wiki_files.items():
        t = pq.read_table(fetch("wikipedia", f), columns=["id", "text"])
        for wid, text in zip(t.column("id").to_pylist(), t.column("text").to_pylist(), strict=True):
            passage = ""
            for para in str(text).split("\n"):
                para = para.strip()
                if len(para) < 80:
                    continue
                passage = f"{passage}\n{para}".strip()
                if len(passage) >= 600:
                    break
            if 600 <= len(passage) <= 2500:
                p = summ(lang, passage)
                add(lang, "summ_wiki", f"wiki-{lang}-{wid}", p, [passage], passage)
    return out


def audit_prompts(
    cands: dict[tuple[str, str], list[dict[str, Any]]], guard: BenchGuard
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], Counter[str]]:
    """Rules (a)-(d) of D-035 Amendment 1; returns the surviving pools and drop counts by rule."""
    drops: Counter[str] = Counter()
    seen: set[str] = set()
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(cands):
        lang, task = key
        tag = f"{lang}/{task}"
        keep = []
        for r in sorted(cands[key], key=lambda r: r["id"]):
            if not 10 <= len(r["prompt"]) <= 4000:
                drops[f"d_length:{tag}"] += 1
                continue
            if r["native"] is not None and not lang_script_fraction(r["native"], lang) >= 0.5:
                drops[f"c_script:{tag}"] += 1
                continue
            dup = f"{norm(' '.join(r['parts']))[:200].lower()}|{lang}|{task}"
            if dup in seen:
                drops[f"b_duplicate:{tag}"] += 1
                continue
            if guard.leaks(*r["parts"]):  # content only: bench instruction templates are shared
                drops[f"a_bench_overlap:{tag}"] += 1
                continue
            seen.add(dup)
            keep.append(r)
        pools[key] = keep
    return pools, drops


def build(bench_dir: Path = DEFAULT_BENCH, out_dir: Path = OUT) -> dict[str, Any]:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    guard = BenchGuard(bench_dir)
    pools, drops = audit_prompts(candidates(cfg), guard)
    rng = random.Random(SEED)
    for v in pools.values():
        rng.shuffle(v)
    # first-version conversations (already answered) are taken first where they survive the audit
    v1: set[str] = set()
    for name in ("hind", "hen"):
        path = out_dir / f"{name}.jsonl"
        if path.exists():
            v1 |= {json.loads(x)["id"] for x in path.read_text("utf-8").splitlines()}
    for v in pools.values():
        v.sort(key=lambda r: r["id"] not in v1)  # stable: v1 rows first, else shuffled order

    used: set[str] = set()

    def take(lang: str, task: str, n: int) -> list[dict[str, Any]]:
        got = [r for r in pools.get((lang, task), []) if r["id"] not in used][: max(n, 0)]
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

    hind: list[dict[str, Any]] = []
    shortfall: dict[str, int] = {}
    for lang, (total, quota) in QUOTA.items():
        rows: list[dict[str, Any]] = []
        for task, n in quota.items():
            want = round(n * SPARE)
            got = take(lang, task, want)
            if len(got) < want:
                shortfall[f"{lang}/{task}"] = want - len(got)
            rows += got
        rows += take(lang, "uc" if lang == "en" else "uc_in", round(total * SPARE) - len(rows))
        if len(rows) != round(total * SPARE):
            raise RuntimeError(f"{lang}: only {len(rows)} of {round(total * SPARE)} available")
        hind += rows
    hen = [r for r in hind if r["lang"] == "en"]
    for task, n in HEN_EXTRA.items():
        got = take("en", task, n)
        if len(got) < n:
            shortfall[f"hen/{task}"] = n - len(got)
        hen += got
    hen += take("en", "uc", round(HEN_TOTAL * SPARE) - len(hen))
    if len(hen) != len(hind):
        raise RuntimeError(f"hen pool {len(hen)} != hind pool {len(hind)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, prow in (("hind", hind), ("hen", hen)):
        rng.shuffle(prow)
        (out_dir / f"{name}_pool.jsonl").write_bytes(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prow).encode()
        )
    manifest = {
        "decision": "D-035 Amendment 1",
        "seed": SEED,
        "spare": SPARE,
        "window_chars": WINDOW,
        "bench_rows_guarded": guard.rows,
        "sources": {
            k: {"repo": r, "revision": v, "licence": lic} for k, (r, v, lic) in SOURCES.items()
        },
        "prompt_audit_drops": dict(sorted(drops.items())),
        "available_after_audit": {f"{k[0]}/{k[1]}": len(v) for k, v in sorted(pools.items())},
        "first_version_reused": {
            n: sum(r["id"] in v1 for r in prow) for n, prow in (("hind", hind), ("hen", hen))
        },
        "task_shortfall_filled_by_filler": shortfall,
        "pool_counts": {
            name: dict(sorted(Counter(f"{r['lang']}/{r['task']}" for r in prow).items()))
            for name, prow in (("hind", hind), ("hen", hen))
        },
    }
    (out_dir / "manifest_v2.json").write_bytes(json.dumps(manifest, indent=1).encode())
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    m = build(out_dir=a.out)
    keys = ("first_version_reused", "task_shortfall_filled_by_filler", "pool_counts")
    print(json.dumps({k: m[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()

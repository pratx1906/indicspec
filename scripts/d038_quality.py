"""D-038: answer quality and completion per model and language (QA gold presence, translation chrF).

Decodes each request's output token ids with its model's tokenizer (HF cache, offline) and scores
them against the benchmark references. Run in the WSL CPU venv:
    PYTHONPATH=src python scripts/d038_quality.py --out results/tables/d038_quality.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import unicodedata
from pathlib import Path

HUB = Path.home() / ".cache/huggingface/hub"
REPOS = {"qwen3-4b": "models--Qwen--Qwen3-4B", "gemma-4-e4b": "models--google--gemma-4-E4B-it"}


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, n + 1):
        hc = collections.Counter(h[i : i + k] for i in range(len(h) - k + 1))
        rc = collections.Counter(r[i : i + k] for i in range(len(r) - k + 1))
        m = sum((hc & rc).values())
        if hc:
            ps.append(m / sum(hc.values()))
        if rc:
            rs.append(m / sum(rc.values()))
    p = sum(ps) / len(ps) if ps else 0.0
    q = sum(rs) / len(rs) if rs else 0.0
    return 0.0 if p + q == 0 else 100 * (1 + beta**2) * p * q / (beta**2 * p + q)


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold()


def main() -> None:
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    refs = {}
    for t in ("qa", "translation"):
        for line in Path(f"data/bench/{t}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["split"] == "report":
                refs[(r["lang"], f"{t}:{r['item_id']}")] = r
    toks = {
        m: Tokenizer.from_file(str(sorted((HUB / d).glob("snapshots/*"))[-1] / "tokenizer.json"))
        for m, d in REPOS.items()
    }
    acc: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob("results/raw/tokvspec_*/*/requests.jsonl"):
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("error") or r["concurrency"] != 1 or not r["arm"].startswith("A0"):
                continue  # quality of plain decoding at one user (drafters do not change answers)
            ref = refs.get((r["language"], r["prompt_id"]))
            if not ref:
                continue
            text = toks[r["model"]].decode(r["output_token_ids"], skip_special_tokens=True)
            key = (r["model"], r["language"])
            acc[key]["capped"].append(float(r["output_tokens"] >= 1024))
            if r["task"] == "translation":
                acc[key]["chrf"].append(chrf(text, ref["reference_text"]))
            else:
                golds = ref["meta"].get("gold_answers", [])
                acc[key]["qa_gold"].append(float(any(g and norm(g) in norm(text) for g in golds)))
    out = {
        f"{m}|{lang}": {
            k: round(100 * sum(v) / len(v) if k != "chrf" else sum(v) / len(v), 1)
            for k, v in d.items()
        }
        | {"n": len(d["capped"])}
        for (m, lang), d in sorted(acc.items())
    }
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()

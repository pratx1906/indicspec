"""D-035 Amendment 1: answer-side audit of the drafter-training set, and the final training files.

Reads the prompt pools (``data/train/d035/{hind,hen}_pool.jsonl``, from ``train_data``) and the
target's answers (``speculators regenerate-responses`` output: ``input_ids``, ``loss_mask``, decoded
``text``), applies rules (e)-(g), and fills each language's quota in pool order:

- (e) empty answer: dropped;
- (f) degenerate answer: at least 200 answer tokens and fewer than 30% distinct token 8-grams;
- (g) wrong language: the answer should be in an Indian language (every Indian-language task except
  translation into English) but fewer than half of its letters are in that script.

Answers that reach the 1,024-token cap are kept (they are the model's own output) and counted.

Writes ``<work>/<name>/rows.jsonl`` (``input_ids``, ``loss_mask``) for training and
``data/train/d035/audit.json``: drops by rule, language and task; final counts and token totals;
shortfalls; SHA-256 of every input and output file; and a fixed sample of 10 answers per language
and task for reading.

    python -m indicspec.drafters.train_audit --answers ~/.cache/indicspec/d035/answers.jsonl \
        --work ~/.cache/indicspec/d035
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from indicspec.data.build import lang_script_fraction, sha256_file
from indicspec.drafters.train_data import HEN_TOTAL, INDIC, OUT, QUOTA

ANSWER_MARK = "<|im_start|>assistant\n"
THINK_EMPTY = "<think>\n\n</think>\n\n"
CAP = 1024
MIN_DEGENERATE_LEN = 200
MIN_DISTINCT_8GRAMS = 0.30


def answer_text(full: str) -> str:
    a = full.rsplit(ANSWER_MARK, 1)[-1]
    if a.startswith(THINK_EMPTY):
        a = a[len(THINK_EMPTY) :]
    return a.replace("<|im_end|>", "").strip()


def distinct_8gram_ratio(ids: list[int]) -> float:
    grams = [tuple(ids[i : i + 8]) for i in range(len(ids) - 7)]
    return len(set(grams)) / len(grams) if grams else 1.0


def expects_indic(lang: str, task: str) -> bool:
    return lang in INDIC and task != "xx2en"


def check(lang: str, task: str, ans_ids: list[int], text: str) -> str | None:
    """The rule that drops this answer, or None if it passes."""
    if not ans_ids or not text:
        return "e_empty"
    if len(ans_ids) >= MIN_DEGENERATE_LEN and distinct_8gram_ratio(ans_ids) < MIN_DISTINCT_8GRAMS:
        return "f_degenerate"
    frac = lang_script_fraction(text, lang)  # nan when the answer has no letters (e.g. "1265")
    if expects_indic(lang, task) and frac == frac and frac < 0.5:
        return "g_wrong_language"
    return None


def totals(name: str) -> dict[str, int]:
    if name == "hen":
        return {"en": HEN_TOTAL}
    return {lang: total for lang, (total, _) in QUOTA.items()}


def run(answers: Path, work: Path, data_dir: Path = OUT, seed: int = 0) -> dict[str, Any]:
    by_id: dict[str, dict[str, Any]] = {}
    with answers.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_id[str(r.get("primary_id") or r.get("id"))] = r
    report: dict[str, Any] = {"decision": "D-035 Amendment 1", "inputs": {}, "outputs": {}}
    report["inputs"]["answers.jsonl"] = sha256_file(answers)
    rng = random.Random(seed)
    for name in ("hind", "hen"):
        pool_path = data_dir / f"{name}_pool.jsonl"
        report["inputs"][pool_path.name] = sha256_file(pool_path)
        pool = [json.loads(x) for x in pool_path.read_text("utf-8").splitlines()]
        want = totals(name)
        got: Counter[str] = Counter()
        drops: Counter[str] = Counter()
        missing: Counter[str] = Counter()
        capped: Counter[str] = Counter()
        tokens: dict[str, Counter[str]] = defaultdict(Counter)
        task_counts: Counter[str] = Counter()
        samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        out_dir = work / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_path = out_dir / "rows.jsonl"
        with rows_path.open("w", encoding="utf-8") as out:
            for p in pool:
                lang, task = p["lang"], p["task"]
                if got[lang] >= want.get(lang, 0):
                    continue
                r = by_id.get(p["id"])
                if r is None:
                    missing[f"{lang}/{task}"] += 1
                    continue
                ids, mask = r["input_ids"], r["loss_mask"]
                ans_ids = [t for t, m in zip(ids, mask, strict=True) if m]
                text = answer_text(r.get("text", ""))
                rule = check(lang, task, ans_ids, text)
                if rule is not None:
                    drops[f"{rule}:{lang}/{task}"] += 1
                    continue
                got[lang] += 1
                task_counts[f"{lang}/{task}"] += 1
                capped[lang] += len(ans_ids) >= CAP
                tokens[lang]["prompt"] += len(ids) - len(ans_ids)
                tokens[lang]["answer"] += len(ans_ids)
                out.write(json.dumps({"input_ids": ids, "loss_mask": mask}) + "\n")
                key = f"{lang}/{task}"
                if len(samples[key]) < 10 and rng.random() < 0.05:
                    samples[key].append(
                        {
                            "id": p["id"],
                            "prompt": p["messages"][0]["content"][:300],
                            "answer": text[:400],
                        }
                    )
        report["outputs"][name] = {
            "rows_file": str(rows_path),
            "rows_sha256": sha256_file(rows_path),
            "final_counts": dict(sorted(got.items())),
            "quota": want,
            "shortfall": {k: v - got[k] for k, v in want.items() if got[k] < v},
            "final_task_counts": dict(sorted(task_counts.items())),
            "answer_drops": dict(sorted(drops.items())),
            "not_yet_answered": dict(sorted(missing.items())),
            "answers_at_1024_cap": dict(sorted(capped.items())),
            "tokens": {k: dict(v) for k, v in sorted(tokens.items())},
            "samples": dict(sorted(samples.items())),
        }
    (data_dir / "audit.json").write_bytes(json.dumps(report, indent=1, ensure_ascii=False).encode())
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    rep = run(a.answers, a.work)
    for name, o in rep["outputs"].items():
        print(name, "final", o["final_counts"], "shortfall", o["shortfall"])
        print("  drops", sum(o["answer_drops"].values()), "capped", o["answers_at_1024_cap"])


if __name__ == "__main__":
    main()

"""P2 stage 0 (D-031): how often does a small drafter predict Qwen3-4B's next word? (exploratory)

The go/no-go for building an Indic-vocabulary drafter. For each logged greedy Qwen3-4B answer (A0,
one user, repeat 0 of confirm_vllm_4b; the first ``--n`` items per language), at every word boundary
the drafter sees the decoded prompt plus the answer so far as plain text and greedily writes up to
12 of its own tokens; agreement = its first word equals Qwen's next word (a1), and its first two
words equal Qwen's next two (a2). A drafter that speculates whole words needs a1 well above
zero: the go rule in D-031 is a1 >= 0.25 on Dravidian text for some Indic-tokenizer drafter.

Drafters: Qwen3-0.6B (same tokenizer, the control), Sarvam-1 (Indic tokenizer), Gemma 4 E4B (Indic-
friendly tokenizer). Runs in the vLLM venv (torch + transformers) on the GPU:
  PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/p2_stage0.py --n 20
Writes results/raw/p2_stage0/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DRAFTERS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "sarvam-1": "sarvamai/sarvam-1",
    "gemma-4-e4b": "google/gemma-4-E4B-it",
}
LANGS = ("en", "ta", "te", "kn", "ml")


def load_items(n: int) -> list[dict]:
    import yaml

    from indicspec.harness.sweep import load_prompts
    from indicspec.rawio import read_jsonl

    raw = REPO / "results/raw/confirm_vllm_4b"
    cfg = yaml.safe_load((raw / "config.yaml").read_text(encoding="utf-8"))
    ps, _ = load_prompts(
        REPO / "data/bench",
        "report",
        cfg["languages"],
        cfg["tasks"],
        int(cfg["max_model_len"]) - int(cfg["max_tokens"]),
        int(cfg["max_prompts_per_cell"]),
        int(cfg["seed"]),
    )
    prompts = {(lang, p.prompt_id): p.token_ids for lang, xs in ps.items() for p in xs}
    order = {lang: [p.prompt_id for p in xs] for lang, xs in ps.items()}
    rows = {}
    for block in raw.glob("vllm-A0-*"):
        for r in read_jsonl(block / "requests.jsonl"):
            ok = int(r["concurrency"]) == 1 and int(r.get("repeat", 0)) == 0
            if ok and r.get("output_token_ids"):
                rows[(r["language"], r["prompt_id"])] = r["output_token_ids"]
    items = []
    for lang in LANGS:
        for pid in [p for p in order[lang] if (lang, p) in rows][:n]:
            items.append(
                {
                    "lang": lang,
                    "pid": pid,
                    "prompt": prompts[(lang, pid)],
                    "answer": rows[(lang, pid)],
                }
            )
    return items


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-words", type=int, default=30)
    a = ap.parse_args()
    items = load_items(a.n)
    qtok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",  # pinned in configs/models.yaml
        local_files_only=True,
    )
    out_dir = REPO / "results/raw/p2_stage0"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"n_per_lang": a.n, "max_words": a.max_words, "drafters": {}}
    for name, repo in DRAFTERS.items():
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
            model = (
                AutoModelForCausalLM.from_pretrained(
                    repo, local_files_only=True, torch_dtype=torch.bfloat16
                )
                .to("cuda")
                .eval()
            )
        except Exception as exc:  # e.g. architecture not in this transformers version
            summary["drafters"][name] = {"error": repr(exc)[:300]}
            print(name, "FAILED to load:", repr(exc)[:300], flush=True)
            continue
        stats: dict[str, list[int]] = {lang: [0, 0, 0] for lang in LANGS}  # words, a1, a2
        for it in items:
            ptext = qtok.decode(it["prompt"], skip_special_tokens=False)
            atext = qtok.decode(it["answer"], skip_special_tokens=True)
            spans = [m.span() for m in re.finditer(r"\S+", atext)][: a.max_words]
            for w, (s, e) in enumerate(spans):
                ctx = ptext + atext[:s]
                ids = tok(ctx, return_tensors="pt", add_special_tokens=False).input_ids[:, -2048:]
                with torch.no_grad():
                    gen = model.generate(
                        ids.to("cuda"),
                        max_new_tokens=12,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    )
                cont = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
                dw = cont.split()
                tw = atext[s:e]
                nxt = atext[spans[w + 1][0] : spans[w + 1][1]] if w + 1 < len(spans) else None
                ok1 = bool(dw) and dw[0] == tw
                ok2 = ok1 and nxt is not None and len(dw) > 1 and dw[1] == nxt
                st = stats[it["lang"]]
                st[0] += 1
                st[1] += ok1
                st[2] += ok2
        res = {
            lang: {
                "words": v[0],
                "a1": v[1] / v[0] if v[0] else None,
                "a2": v[2] / v[0] if v[0] else None,
            }
            for lang, v in stats.items()
        }
        drav = [stats[x] for x in ("ta", "te", "kn", "ml")]
        dw_, d1 = sum(v[0] for v in drav), sum(v[1] for v in drav)
        res["dravidian_a1"] = d1 / dw_ if dw_ else None
        res["seconds"] = round(time.time() - t0, 1)
        summary["drafters"][name] = res
        print(name, json.dumps(res), flush=True)
        del model
        torch.cuda.empty_cache()
    indic = [summary["drafters"][d].get("dravidian_a1") or 0 for d in ("sarvam-1", "gemma-4-e4b")]
    summary["go"] = max(indic) >= 0.25
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    a1 = {k: v.get("dravidian_a1") for k, v in summary["drafters"].items()}
    print("GO" if summary["go"] else "NO-GO", json.dumps(a1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

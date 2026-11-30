"""D-036 stage 0: offline replay of text-level drafting against Qwen3-4B greedy answers.

Run in the vLLM venv (GPU), one model at a time:
    PYTHONPATH=src python scripts/replay_textdraft.py target        # Qwen3-4B answers
    PYTHONPATH=src python scripts/replay_textdraft.py draft <name>  # one text drafter
    PYTHONPATH=src python scripts/replay_textdraft.py cost <name>   # decode ms at 1/8/32 seqs
    PYTHONPATH=src python scripts/replay_textdraft.py copier        # copier + word oracle
Outputs go to results/raw/replay_d036/ (append-only: a step refuses to overwrite its output).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

from indicspec.harness.sweep import load_prompts
from indicspec.tokens.vocab import vocab_bytes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/raw/replay_d036"
HUB = Path.home() / ".cache/huggingface/hub"
LANGS = ["en", "hi", "ta", "te", "kn", "ml"]
TASKS = ["chat", "qa", "summarisation", "translation"]
N_PER_LANG = 64
MAX_NEW = 256
DRAFTERS = {  # name -> (hub repo dir, chat template?, drafter tokens per step)
    "qwen3-0.6b": ("models--Qwen--Qwen3-0.6B", True, 6),
    "sarvam-1": ("models--sarvamai--sarvam-1", False, 6),
    "gemma-4-e4b": ("models--google--gemma-4-E4B-it", True, 6),
    "lumma-0.6b": ("models--FrontiersMind--Lumma-0.6B-Instruct", True, 6),
}


def snap(repo_dir: str) -> str:
    return sorted(glob.glob(str(HUB / repo_dir / "snapshots/*")))[-1]


TARGET = snap("models--Qwen--Qwen3-4B")


def prompts() -> list[dict]:
    by_lang, _ = load_prompts(ROOT / "data/bench", "tuning", LANGS, TASKS, 3840, N_PER_LANG, 1234)
    msgs = {}
    for t in TASKS:
        for line in (ROOT / f"data/bench/{t}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["split"] == "tuning":
                msgs[(r["lang"], f"{r['task']}:{r['item_id']}")] = r["messages"]
    return [
        {
            "lang": p.language,
            "pid": p.prompt_id,
            "task": p.task,
            "ids": p.token_ids,
            "messages": msgs[(p.language, p.prompt_id)],
        }
        for lang in LANGS
        for p in by_lang[lang]
    ]


def write_new(path: Path, rows: list[dict] | dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists (append-only); delete nothing, choose a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, dict):
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    else:
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )


def run_target() -> None:
    from vllm import LLM, SamplingParams

    ps = prompts()
    llm = LLM(
        model=TARGET, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0
    )
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW, ignore_eos=False)
    outs = llm.generate([{"prompt_token_ids": p["ids"]} for p in ps], sp)
    rows = []
    for p, o in zip(ps, outs, strict=True):
        rows.append(
            {
                "lang": p["lang"],
                "pid": p["pid"],
                "task": p["task"],
                "messages": p["messages"],
                "answer_ids": list(o.outputs[0].token_ids),
            }
        )
    write_new(OUT / "answers.jsonl", rows)
    print("answers", len(rows))


def answer_bytes(ids: list[int], vb: dict[int, bytes]) -> tuple[bytes, list[int]]:
    """Concatenated bytes and the end offset of every token."""
    out, ends = bytearray(), []
    for t in ids:
        out += vb.get(t, b"")
        ends.append(len(out))
    return bytes(out), ends


def complete_prefix(b: bytes) -> int:
    """Length of the longest prefix of b that is valid UTF-8 (drop a trailing partial character)."""
    for cut in range(len(b), max(-1, len(b) - 4), -1):
        try:
            b[:cut].decode("utf-8")
            return cut
        except UnicodeDecodeError:
            continue
    return 0


def accepted_tokens(
    ans: bytes, ends: list[int], t: int, start: int, draft: bytes
) -> tuple[int, int]:
    """Target tokens from t covered by the matched drafted bytes (optimistic, conservative)."""
    m = 0
    lim = min(len(draft), len(ans) - start)
    while m < lim and draft[m] == ans[start + m]:
        m += 1
    covered = start + m
    acc = 0
    for j in range(t, len(ends)):
        if ends[j] <= covered:
            acc += 1
        else:
            break
    frontier_cut = 1 if acc > 0 and m < len(draft) else 0
    return acc, max(0, acc - frontier_cut)


def drafter_prefix(name: str, tok, messages: list[dict]) -> str:
    if DRAFTERS[name][1]:
        kw = {"enable_thinking": False} if name.startswith("qwen3") else {}
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    return messages[-1]["content"] + "\n\n"


def run_draft(name: str) -> None:
    from vllm import LLM, SamplingParams

    repo, _, kd = DRAFTERS[name]
    rows = [json.loads(x) for x in (OUT / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    vb, _ = vocab_bytes(Path(TARGET) / "tokenizer.json")
    llm = LLM(
        model=snap(repo),
        dtype="bfloat16",
        max_model_len=6144,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=0,
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=kd)
    state = []
    for r in rows:
        ab, ends = answer_bytes(r["answer_ids"], vb)
        state.append(
            {
                "ab": ab,
                "ends": ends,
                "t": 0,
                "steps": 0,
                "acc_opt": 0,
                "acc_con": 0,
                "dtoks": 0,
                "pre": drafter_prefix(name, tok, r["messages"]),
            }
        )
    rounds, t0 = 0, time.time()
    while True:
        live = [s for s in state if s["t"] < len(s["ends"])]
        if not live:
            break
        ctx = []
        for s in live:
            o = s["ends"][s["t"] - 1] if s["t"] > 0 else 0
            start = complete_prefix(s["ab"][:o])
            s["start"] = start
            ctx.append(s["pre"] + s["ab"][:start].decode("utf-8"))
        outs = llm.generate(ctx, sp, use_tqdm=False)
        for s, o in zip(live, outs, strict=True):
            draft = o.outputs[0].text.encode("utf-8")
            a_opt, a_con = accepted_tokens(s["ab"], s["ends"], s["t"], s["start"], draft)
            s["steps"] += 1
            s["acc_opt"] += a_opt
            s["acc_con"] += a_con
            s["dtoks"] += len(o.outputs[0].token_ids)
            s["t"] += a_con + 1  # advance as the target would (conservative), +1 bonus token
        rounds += 1
    res = [
        {
            "lang": r["lang"],
            "task": r["task"],
            "pid": r["pid"],
            "n_tokens": len(s["ends"]),
            "steps": s["steps"],
            "acc_opt": s["acc_opt"],
            "acc_con": s["acc_con"],
            "drafter_tokens": s["dtoks"],
        }
        for r, s in zip(rows, state, strict=True)
    ]
    write_new(OUT / f"draft_{name}.jsonl", res)
    print(name, "rounds", rounds, "seconds", round(time.time() - t0))


def run_cost(name: str) -> None:
    from vllm import LLM, SamplingParams

    repo = DRAFTERS[name][0] if name in DRAFTERS else "models--Qwen--Qwen3-4B"
    llm = LLM(
        model=snap(repo), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0
    )
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    res = {}
    for c in (1, 8, 32):
        prompt = ["Write a long story about a river." for _ in range(c)]
        llm.generate(prompt, sp, use_tqdm=False)  # warm-up
        t0 = time.time()
        llm.generate(prompt, sp, use_tqdm=False)
        res[str(c)] = 1000 * (time.time() - t0) / 128  # ms per decode step for c sequences
    write_new(OUT / f"cost_{name}.json", res)
    print(name, res)


def run_copier() -> None:
    rows = [json.loads(x) for x in (OUT / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    vb, _ = vocab_bytes(Path(TARGET) / "tokenizer.json")
    ps = {p["pid"] + p["lang"]: p["ids"] for p in prompts()}
    res = []
    for r in rows:
        y = r["answer_ids"]
        ctx = list(ps[r["pid"] + r["lang"]])

        seq: list[int] = []
        index: dict[tuple[int, ...], list[int]] = {}

        def push(tok: int, seq: list[int] = seq, index: dict = index) -> None:
            seq.append(tok)
            p = len(seq)
            for n in range(2, 17):
                if p >= n:
                    index.setdefault(tuple(seq[p - n : p]), []).append(p - n)

        for tok in ctx:
            push(tok)
        t, steps, acc = 0, 0, 0
        while t < len(y):
            prop: list[int] = []
            for n in range(16, 1, -1):  # longest suffix match, window 2-16
                if len(seq) <= n:
                    continue
                starts = index.get(tuple(seq[-n:]), [])
                earlier = [i for i in starts[-3:] if i < len(seq) - n]
                if earlier:
                    i = earlier[-1]
                    prop = seq[i + n : i + n + 24]
                    break
            a = 0
            while a < len(prop) and t + a < len(y) and prop[a] == y[t + a]:
                a += 1
            steps += 1
            acc += a
            for tok in y[t : t + a + 1]:
                push(tok)
            t += a + 1
        ab, ends = answer_bytes(y, vb)
        text = ab.decode("utf-8", errors="replace")
        # oracle: drafting exactly the next W whitespace-separated words, W = 1..3
        oracle = {}
        for w in (1, 2, 3):
            tt, st = 0, 0
            while tt < len(y):
                o = ends[tt - 1] if tt > 0 else 0
                rest = ab[o:].decode("utf-8", errors="replace")
                parts = rest.split(" ")
                take = " ".join(parts[: w + 1]) if parts and parts[0] == "" else " ".join(parts[:w])
                cut = o + len(take.encode("utf-8"))
                a = sum(1 for j in range(tt, len(ends)) if ends[j] <= cut)
                st += 1
                tt += max(a, 0) + 1
            oracle[f"tau_oracle_{w}w"] = len(y) / max(1, st)
        res.append(
            {
                "lang": r["lang"],
                "task": r["task"],
                "pid": r["pid"],
                "n_tokens": len(y),
                "copier_steps": steps,
                "copier_acc": acc,
                "n_words": len(text.split()),
                **oracle,
            }
        )
    write_new(OUT / "copier_oracle.jsonl", res)
    print("copier/oracle rows", len(res))


if __name__ == "__main__":
    os.environ.setdefault("VLLM_WSL2_ENABLE_PIN_MEMORY", "1")
    cmd = sys.argv[1]
    {"target": run_target, "copier": run_copier}.get(cmd, lambda: None)()
    if cmd == "draft":
        run_draft(sys.argv[2])
    if cmd == "cost":
        run_cost(sys.argv[2])

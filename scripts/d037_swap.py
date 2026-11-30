"""D-037 Paper 2 kill test: behaviour-preserving vocabulary extension of Qwen3-4B (Indic).

    python scripts/d037_swap.py vocab   # pick new word tokens by tokens saved (venv-train, CPU)
    python scripts/d037_swap.py train   # new rows + LoRA, self-distillation (venv-train, GPU)
    python scripts/d037_swap.py eval    # swapped vs original on tuning items (venv-vllm, GPU)

New tokens are whole Indian-language words with their leading space. Encoding is done here: known
words become one new id, everything else is encoded exactly as before. Qwen3's pre-tokenizer splits
Indic words at every vowel sign (marks are not letters), so merges alone cannot fix its fertility
(cf. arXiv 2608.26449).
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

HOME = Path.home()
REPO = Path(__file__).resolve().parents[1]
ANS = HOME / ".cache/indicspec/d035/answers.jsonl"
WORK = HOME / ".cache/indicspec/d037"
OUT = REPO / "results/raw/d037_swap"
QWEN = sorted(glob.glob(str(HOME / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*")))[
    -1
]
N_NEW = 24000
MIN_COUNT = 3
MAX_MIN = float(os.environ.get("D037_MAX_MIN", "150"))  # training wall-clock cap, minutes
BASE = os.environ.get("D037_BASE", QWEN)  # continue from a swapped model (probe step 4)
START = int(os.environ.get("D037_START", "0"))  # first training row (continue on unseen rows)
OUT_NAME = os.environ.get("D037_OUT", "model")
INDIC = "ऀ-ൿ"  # Devanagari .. Malayalam blocks
WORD = re.compile(f"( ?)([{INDIC}]+)")
ASSIST = "<|im_start|>assistant\n"


def answer_rows() -> list[dict]:
    seen, rows = set(), []
    for line in ANS.open(encoding="utf-8"):
        r = json.loads(line)
        pid = r.get("primary_id") or r.get("id")
        if pid in seen or ASSIST not in r.get("text", ""):
            continue
        seen.add(pid)
        rows.append(r)
    return rows


def is_indic(s: str) -> bool:
    return re.search(f"[{INDIC}]", s) is not None


class Encoder:
    """Original Qwen3 encoding, except whole known Indian-language words map to one new id."""

    def __init__(self, base_tok, new_tokens: list[str]):
        self.base = base_tok
        self.v0 = len(base_tok)
        self.new = {s: self.v0 + i for i, s in enumerate(new_tokens)}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        last = 0
        for m in WORD.finditer(text):
            key = m.group(1) + m.group(2)
            nid = self.new.get(key)
            if nid is None:
                continue
            if m.start() > last:
                ids += self.base.encode(text[last : m.start()], add_special_tokens=False)
            ids.append(nid)
            last = m.end()
        if last < len(text):
            ids += self.base.encode(text[last:], add_special_tokens=False)
        return ids


def load_encoder():
    from transformers import AutoTokenizer

    base = AutoTokenizer.from_pretrained(QWEN)
    new = json.loads((WORK / "new_tokens.json").read_text(encoding="utf-8"))
    return Encoder(base, new), base, new


# ------------------------------------------------------------------ vocab
def run_vocab() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN)
    counts: collections.Counter[str] = collections.Counter()
    for r in answer_rows():
        ans = r["text"].rsplit(ASSIST, 1)[1]
        if is_indic(ans):
            for m in WORD.finditer(ans):
                counts[m.group(1) + m.group(2)] += 1
    scored = []
    for s, c in counts.items():
        if c >= MIN_COUNT:
            n = len(tok.encode(s, add_special_tokens=False))
            if n > 1:
                scored.append(((n - 1) * c, s, n, c))
    scored.sort(reverse=True)
    chosen = [s for _, s, _, _ in scored[:N_NEW]]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "new_tokens.json").write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")
    tot = sum((n - 1) * c for _, _, n, c in scored[:N_NEW])
    allsave = sum(x[0] for x in scored)
    print(
        f"candidates {len(scored)}, chosen {len(chosen)}, tokens saved on answers {tot} "
        f"({tot / max(1, allsave):.1%} of all candidates' savings)"
    )


# ------------------------------------------------------------------ train
def run_train() -> None:
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM

    enc, base_tok, new = load_encoder()
    v0, n_new = enc.v0, len(new)
    torch.manual_seed(0)
    random.seed(0)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    emb_w = model.get_input_embeddings().weight.data[:v0].clone()  # tied input/output matrix
    for p in model.parameters():
        p.requires_grad_(False)
    full_w = model.get_input_embeddings().weight.data
    if full_w.shape[0] >= v0 + n_new:  # continuing from a swapped model: keep its trained rows
        init = full_w[v0 : v0 + n_new].float().clone()
    else:
        init = torch.stack(
            [emb_w[base_tok.encode(s, add_special_tokens=False)].float().mean(0) for s in new]
        )
    new_rows = nn.Parameter(init.cuda())  # fp32 master copy (bf16 Adam updates lose precision)

    class ExtEmbed(nn.Module):
        def forward(self, ids):
            is_new = ids >= v0
            out = nn.functional.embedding(ids.clamp(max=v0 - 1), emb_w)
            if is_new.any():
                out = out.clone()
                out[is_new] = new_rows[ids[is_new] - v0].to(out.dtype)
            return out

    class ExtHead(nn.Module):
        def forward(self, h):
            return torch.cat([h @ emb_w.T, h @ new_rows.to(h.dtype).T], dim=-1)

    class LoRA(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
            super().__init__()
            self.base = base
            self.a = nn.Parameter(
                torch.randn(r, base.in_features, device="cuda") / math.sqrt(base.in_features)
            )
            self.b = nn.Parameter(torch.zeros(base.out_features, r, device="cuda"))
            self.scale = alpha / r

        def forward(self, x):
            return self.base(x) + (x.float() @ self.a.T @ self.b.T * self.scale).to(x.dtype)

    loras = []
    for layer in model.model.layers:
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for nm in names:
                lo = LoRA(getattr(parent, nm))
                setattr(parent, nm, lo)
                loras.append(lo)
    model.model.embed_tokens = ExtEmbed()
    model.lm_head = ExtHead()
    model.config.vocab_size = v0 + n_new
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_params = [p for lo in loras for p in (lo.a, lo.b)]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 2e-4},
            {"params": [new_rows], "lr": 5e-4, "weight_decay": 0.0},
        ],
        weight_decay=0.0,
    )

    rows = answer_rows()
    indic = [r for r in rows if is_indic(r["text"].rsplit(ASSIST, 1)[1])]
    eng = [r for r in rows if not is_indic(r["text"].rsplit(ASSIST, 1)[1])]
    random.shuffle(eng)
    data = indic + eng[:4000]
    random.shuffle(data)
    print(f"train rows {len(data)} (indic {len(indic)}), new tokens {n_new}", flush=True)
    accum, step, t0, seen_tok, new_tok = 8, 0, time.time(), 0, 0
    skipped_rows = skipped_steps = 0
    model.train()
    print(f"base {BASE} start row {START} cap {MAX_MIN} min", flush=True)
    for i, r in enumerate(data[START:], start=START):
        prefix, ans = r["text"].rsplit(ASSIST, 1)
        p_ids = enc.encode(prefix + ASSIST)
        a_ids = enc.encode(ans)
        if (
            len(p_ids) >= 2000 or not a_ids
        ):  # no answer tokens inside the window -> NaN loss (try 1)
            skipped_rows += 1
            continue
        ids = (p_ids + a_ids)[:2048]
        labels = ([-100] * len(p_ids) + a_ids)[:2048]
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        loss = model(input_ids=x, labels=y).loss / accum
        if not torch.isfinite(loss):
            skipped_rows += 1
            continue
        loss.backward()
        seen_tok += len(a_ids)
        new_tok += sum(1 for t in a_ids if t >= v0)
        if (i + 1) % accum == 0:
            warm = min(1.0, (step + 1) / 50)
            for g, base_lr in zip(opt.param_groups, (2e-4, 5e-4), strict=True):
                g["lr"] = base_lr * warm
            gnorm = torch.nn.utils.clip_grad_norm_([*lora_params, new_rows], 1.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                el = time.time() - t0
                print(
                    f"step {step} rows {i + 1} loss {loss.item() * accum:.3f} new-token share "
                    f"{new_tok / max(1, seen_tok):.2f} {el / 60:.1f} min "
                    f"skipped rows {skipped_rows} steps {skipped_steps}",
                    flush=True,
                )
            if time.time() - t0 > MAX_MIN * 60:
                print(f"time cap reached after {i + 1} rows", flush=True)
                break
    # merge LoRA and write a plain model with a (v0 + n_new)-row tied embedding
    with torch.no_grad():
        for lo in loras:
            lo.base.weight += (lo.b.float() @ lo.a.float() * lo.scale).to(lo.base.weight.dtype)
        for layer in model.model.layers:
            for parent, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for nm in names:
                    setattr(parent, nm, getattr(parent, nm).base)
        full = torch.cat([emb_w, new_rows.data.to(torch.bfloat16)], dim=0)
        emb = nn.Embedding(full.shape[0], full.shape[1], dtype=torch.bfloat16, device="cuda")
        emb.weight.data.copy_(full)
        model.model.embed_tokens = emb
        head = nn.Linear(
            full.shape[1], full.shape[0], bias=False, dtype=torch.bfloat16, device="cuda"
        )
        head.weight = emb.weight
        model.lm_head = head
    model.config.vocab_size = full.shape[0]
    model.config.tie_word_embeddings = True
    model.config.use_cache = True
    out = WORK / OUT_NAME
    model.save_pretrained(out)
    tok = base_tok
    from tokenizers import AddedToken

    tok.add_tokens([AddedToken(s, normalized=False, special=False) for s in new])
    assert len(tok) == full.shape[0], (len(tok), full.shape[0])
    tok.save_pretrained(out)
    print("saved", out, "minutes", round((time.time() - t0) / 60, 1), flush=True)


# ------------------------------------------------------------------ eval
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
    rr = sum(rs) / len(rs) if rs else 0.0
    return 0.0 if p + rr == 0 else 100 * (1 + beta**2) * p * rr / (beta**2 * p + rr)


def run_eval() -> None:
    from vllm import LLM, SamplingParams

    items = [
        json.loads(x)
        for x in (REPO / "results/raw/replay_d036/answers.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    refs = {}
    for t in ("qa", "translation"):
        for line in (REPO / f"data/bench/{t}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["split"] == "tuning":
                refs[(r["lang"], f"{t}:{r['item_id']}")] = r
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    results = {}
    for name, path in (("original", QWEN), ("swapped", str(WORK / "model"))):
        llm = LLM(
            model=path, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.85, seed=0
        )
        tok = llm.get_tokenizer()
        texts = [
            tok.apply_chat_template(
                it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for it in items
        ]
        if name == "swapped":
            enc, _, _ = load_encoder()
            prompts = [{"prompt_token_ids": enc.encode(t)} for t in texts]
        else:
            prompts = [{"prompt_token_ids": tok.encode(t, add_special_tokens=False)} for t in texts]
        outs = llm.generate(prompts, sp)
        rows = []
        for it, o in zip(items, outs, strict=True):
            text = o.outputs[0].text
            ref = refs.get((it["lang"], it["pid"]))
            row = {
                "lang": it["lang"],
                "task": it["task"],
                "pid": it["pid"],
                "n_tokens": len(o.outputs[0].token_ids),
                "n_words": len(text.split()),
                "text": text,
            }
            if it["task"] == "translation" and ref:
                row["chrf"] = chrf(text, ref["reference_text"])
            if it["task"] == "qa" and ref:
                row["gold"] = float(
                    any(g and g in text for g in ref["meta"].get("gold_answers", []))
                )
            rows.append(row)
        results[name] = rows
        del llm
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        (OUT / f"outputs_{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    summ = {}
    for name, rows in results.items():
        for lang in ("en", "hi", "ta", "te", "kn", "ml"):
            rs = [r for r in rows if r["lang"] == lang]
            tw = sum(r["n_tokens"] for r in rs) / max(1, sum(r["n_words"] for r in rs))
            cf = [r["chrf"] for r in rs if "chrf" in r]
            gd = [r["gold"] for r in rs if "gold" in r]
            summ[f"{name}|{lang}"] = {
                "tokens_per_word": tw,
                "chrf": sum(cf) / max(1, len(cf)),
                "qa_gold": 100 * sum(gd) / max(1, len(gd)),
                "n": len(rs),
            }
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    for k, v in summ.items():
        print(k, {a: round(b, 2) for a, b in v.items()})


if __name__ == "__main__":
    {"vocab": run_vocab, "train": run_train, "eval": run_eval}[sys.argv[1]]()

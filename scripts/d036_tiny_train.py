"""D-036 stage 1: train a small text-level drafter (Llama-style, Sarvam-1 tokenizer) from scratch.

Data: Qwen3-4B greedy answers from D-035 (``~/.cache/indicspec/d035/answers.jsonl``; leakage-guarded
prompts, no benchmark text) as prompt + blank line + answer, plain text. Looping answers dropped.
Saved in Hugging Face format so vLLM can serve it unchanged.

    python scripts/d036_tiny_train.py <small|medium> [epochs]      (run in venv-train, GPU)
"""

from __future__ import annotations

import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

HOME = Path.home()
ANS = HOME / ".cache/indicspec/d035/answers.jsonl"
SARVAM = sorted(
    glob.glob(str(HOME / ".cache/huggingface/hub/models--sarvamai--sarvam-1/snapshots/*"))
)[-1]
SIZES = {
    "small": dict(
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        lr=1e-3,
    ),
    "medium": dict(
        hidden_size=768,
        intermediate_size=2304,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        lr=6e-4,
    ),
}
SEQ, BATCH, SEED = 2048, 8, 0  # batch 16 filled 23.6 of 24.5 GB (68k-vocab logits)
USER, ASSIST, END = "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_end|>"
THINK = "<think>\n\n</think>\n\n"


def distinct8(ids: list[int]) -> float:
    g = [tuple(ids[i : i + 8]) for i in range(len(ids) - 7)]
    return len(set(g)) / len(g) if g else 1.0


def samples() -> list[str]:
    seen, out, dropped = set(), [], 0
    for line in ANS.open(encoding="utf-8"):
        r = json.loads(line)
        pid = r.get("primary_id") or r.get("id")
        if pid in seen:
            continue
        seen.add(pid)
        text = r.get("text", "")
        if USER not in text or ASSIST not in text:
            continue
        prompt = text.split(USER, 1)[1].split(END, 1)[0].strip()
        ans = text.rsplit(ASSIST, 1)[1]
        ans = ans[len(THINK) :] if ans.startswith(THINK) else ans
        ans = ans.replace(END, "").strip()
        a_ids = [t for t, m in zip(r["input_ids"], r["loss_mask"], strict=True) if m]
        if not ans or (len(a_ids) >= 200 and distinct8(a_ids) < 0.30):
            dropped += 1
            continue
        out.append(prompt + "\n\n" + ans)
    print("samples", len(out), "dropped", dropped, flush=True)
    return out


def main() -> None:
    size = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out_dir = HOME / f".cache/indicspec/d036/tiny-{size}"
    torch.manual_seed(SEED)
    random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(SARVAM)
    docs = samples()
    random.shuffle(docs)
    n_val = max(200, len(docs) // 100)
    stream: dict[str, list[int]] = {"train": [], "val": []}
    for i, d in enumerate(docs):
        ids = [tok.bos_token_id, *tok(d, add_special_tokens=False).input_ids, tok.eos_token_id]
        stream["val" if i < n_val else "train"].extend(ids)
    data = {k: torch.tensor(v[: len(v) // SEQ * SEQ]).view(-1, SEQ) for k, v in stream.items()}
    print(
        {k: tuple(v.shape) for k, v in data.items()},
        "train tokens",
        data["train"].numel(),
        flush=True,
    )
    hp = dict(SIZES[size])
    lr = hp.pop("lr")
    cfg = LlamaConfig(
        vocab_size=len(tok),
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        rope_theta=10000.0,
        torch_dtype="bfloat16",
        **hp,
    )
    model = LlamaForCausalLM(cfg).cuda()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    steps = epochs * (len(data["train"]) // BATCH)
    warm = max(100, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))),
    )

    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(data["val"]), BATCH):
                x = data["val"][i : i + BATCH].cuda()
                tot += model(input_ids=x, labels=x).loss.item() * len(x)
                n += len(x)
        model.train()
        return tot / max(1, n)

    step, t0 = 0, time.time()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(data["train"]))
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            x = data["train"][perm[i : i + BATCH]].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                print(
                    f"ep {ep} step {step}/{steps} loss {loss.item():.3f} "
                    f"{(time.time() - t0) / step:.3f}s/step",
                    flush=True,
                )
            if step % 1000 == 0:
                print(f"val_loss {val_loss():.3f} at step {step}", flush=True)
    print(f"final val_loss {val_loss():.3f}", flush=True)
    model.to(torch.bfloat16).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print("saved", out_dir, "minutes", round((time.time() - t0) / 60, 1), flush=True)


if __name__ == "__main__":
    main()

"""D-037 Amendment 1: recipe v2 pilot for the Indic word-token swap of Qwen3-4B (venv-train, GPU).

Frozen original model; trains only new input and output rows (untied for new words only), with
norm-matched input init, first-piece output init, cosine learning rate, and a held-out
per-character loss check at step 0 and every EVAL_EVERY updates. Variant b adds rank-16
adapters at a 10x lower rate.

    python scripts/d037_v2.py a [minutes]      # embeddings only
    python scripts/d037_v2.py b [minutes]      # embeddings + low-rate adapters
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d037_probe as pr
import d037_swap as sw

EVAL_EVERY = 100
ACCUM = 8
LR_ROWS, LR_LORA = 1e-3, 2e-5
START_ROW = 0  # rows are drawn from the same seeded order; held-out rows are past 19,640


def main() -> None:
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM

    variant = sys.argv[1]
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
    enc, base_tok, new = sw.load_encoder()
    v0, n_new = enc.v0, len(new)
    torch.manual_seed(0)
    random.seed(0)
    model = AutoModelForCausalLM.from_pretrained(sw.QWEN, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    emb_w = model.get_input_embeddings().weight.data[:v0].clone()
    for p in model.parameters():
        p.requires_grad_(False)
    target_norm = float(emb_w.float().norm(dim=1).median())
    pieces = [base_tok.encode(s, add_special_tokens=False) for s in new]
    mean_in = torch.stack([emb_w[p].float().mean(0) for p in pieces])
    mean_in = mean_in / mean_in.norm(dim=1, keepdim=True) * target_norm
    new_in = nn.Parameter(mean_in.cuda())
    new_out = nn.Parameter(torch.stack([emb_w[p[0]].float() for p in pieces]).cuda())

    class ExtEmbed(nn.Module):
        def forward(self, ids):
            is_new = ids >= v0
            out = nn.functional.embedding(ids.clamp(max=v0 - 1), emb_w)
            if is_new.any():
                out = out.clone()
                out[is_new] = new_in[ids[is_new] - v0].to(out.dtype)
            return out

    class ExtHead(nn.Module):
        def forward(self, h):
            return torch.cat([h @ emb_w.T, h @ new_out.to(h.dtype).T], dim=-1)

    loras: list = []
    if variant == "b":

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
    groups = [{"params": [new_in, new_out], "lr": LR_ROWS}]
    lora_params = [p for lo in loras for p in (lo.a, lo.b)]
    if lora_params:
        groups.append({"params": lora_params, "lr": LR_LORA})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]

    # held-out subset (fixed): the probe's answers, first 80 Indian-language and 20 English
    held = pr.heldout()
    ind = [r for r in held if sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])][:80]
    en = [r for r in held if not sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])][:20]

    def evaluate() -> dict[str, float]:
        model.eval()
        tot: dict[str, list[float]] = {"indic": [0.0, 0.0], "en": [0.0, 0.0]}
        with torch.no_grad():
            for r in ind + en:
                prefix, ans = r["text"].rsplit(sw.ASSIST, 1)
                ans = ans.replace("<|im_end|>", "")
                if len(base_tok.encode(prefix + sw.ASSIST + ans, add_special_tokens=False)) > 2048:
                    continue
                p_ids, a_ids = enc.encode(prefix + sw.ASSIST), enc.encode(ans)
                ids = p_ids + a_ids
                logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
                lp = torch.log_softmax(logits[len(p_ids) - 1 : len(ids) - 1], dim=-1)
                nll = -lp.gather(1, torch.tensor(a_ids, device="cuda")[:, None]).sum().item()
                k = "indic" if sw.is_indic(ans) else "en"
                tot[k][0] += nll
                tot[k][1] += len(ans)
        model.train()
        return {k: v[0] / max(1.0, v[1]) for k, v in tot.items()}

    data = pr.ordered_data()[: pr.TRAINED_ROWS + 4000]  # never the held-out rows
    est_steps = int(minutes * 60 / 5.5)  # about 5.5 s per update of 8 rows (first run)
    log = {"variant": variant, "minutes": minutes, "evals": []}
    t0 = time.time()
    e = evaluate()
    log["evals"].append({"step": 0, "minutes": 0.0, **e})
    print(f"eval step 0 {e}", flush=True)
    step, skipped = 0, 0
    model.train()
    for i, r in enumerate(data):
        prefix, ans = r["text"].rsplit(sw.ASSIST, 1)
        p_ids, a_ids = enc.encode(prefix + sw.ASSIST), enc.encode(ans)
        if len(p_ids) >= 2000 or not a_ids:
            skipped += 1
            continue
        ids = (p_ids + a_ids)[:2048]
        labels = ([-100] * len(p_ids) + a_ids)[:2048]
        loss = model(
            input_ids=torch.tensor([ids], device="cuda"),
            labels=torch.tensor([labels], device="cuda"),
        ).loss
        if not torch.isfinite(loss):
            skipped += 1
            continue
        (loss / ACCUM).backward()
        if (i + 1) % ACCUM:
            continue
        frac = min(1.0, step / max(1, est_steps))
        sched = min(1.0, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g, b in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = b * sched
        gn = torch.nn.utils.clip_grad_norm_([new_in, new_out, *lora_params], 1.0)
        if torch.isfinite(gn):
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % EVAL_EVERY == 0:
            e = evaluate()
            el = (time.time() - t0) / 60
            log["evals"].append({"step": step, "minutes": round(el, 1), **e})
            print(f"eval step {step} {el:.1f} min {e} skipped {skipped}", flush=True)
        if time.time() - t0 > minutes * 60:
            break
    e = evaluate()
    log["evals"].append({"step": step, "minutes": round((time.time() - t0) / 60, 1), **e})
    print(f"eval final step {step} {e}", flush=True)
    out = sw.REPO / "results/raw/d037_swap" / f"pilot_v2{variant}.json"
    out.write_text(json.dumps(log, indent=1), encoding="utf-8")
    torch.save(
        {"new_in": new_in.data.cpu(), "new_out": new_out.data.cpu()},
        sw.WORK / f"pilot_v2{variant}_rows.pt",
    )


if __name__ == "__main__":
    main()

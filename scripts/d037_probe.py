"""D-037 probe: will more training close the swapped model's quality gap? (venv-train, GPU)

    python scripts/d037_probe.py loss <model_dir|original> <tag>   # loss per character, held out
    python scripts/d037_probe.py coverage                          # training frequency of new words

Held-out answers: D-035 answer rows the kill-test run never reached (same seeded order as
d037_swap.train, which stopped after 15,640 rows). Loss: negative log-likelihood of the answer
text per character (nats/char), comparable across tokenizers, split into characters covered by new
word tokens vs the rest, and English vs Indian languages.
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d037_swap as sw

TRAINED_ROWS = 15640
N_INDIC, N_EN = 200, 60
OUT = sw.REPO / "results/raw/d037_swap"


def ordered_data() -> list[dict]:
    random.seed(0)
    rows = sw.answer_rows()
    indic = [r for r in rows if sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])]
    eng = [r for r in rows if not sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])]
    random.shuffle(eng)
    data = indic + eng[:4000]
    random.shuffle(data)
    return data


def heldout() -> list[dict]:
    rest = ordered_data()[
        TRAINED_ROWS + 4000 :
    ]  # a margin past the rows the probe's step 4 may train on
    ind = [r for r in rest if sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])][:N_INDIC]
    en = [r for r in rest if not sw.is_indic(r["text"].rsplit(sw.ASSIST, 1)[1])][:N_EN]
    return ind + en


def offsets(text: str, enc: sw.Encoder, base_tok, swapped: bool) -> tuple[list[int], list[int]]:
    """Token ids and each token's start character offset in text (exact, from the tokenizer)."""
    if not swapped:
        o = base_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return o["input_ids"], [st for st, _ in o["offset_mapping"]]
    ids: list[int] = []
    starts: list[int] = []
    last = 0

    def base(span_start: int, span: str) -> None:
        o = base_tok(span, add_special_tokens=False, return_offsets_mapping=True)
        ids.extend(o["input_ids"])
        starts.extend(span_start + st for st, _ in o["offset_mapping"])

    for m in sw.WORD.finditer(text):
        nid = enc.new.get(m.group(1) + m.group(2))
        if nid is None:
            continue
        if m.start() > last:
            base(last, text[last : m.start()])
        ids.append(nid)
        starts.append(m.start())
        last = m.end()
    if last < len(text):
        base(last, text[last:])
    return ids, starts


def run_loss(model_dir: str, tag: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    enc, base_tok, _ = sw.load_encoder()
    swapped = model_dir != "original"
    path = model_dir if swapped else sw.QWEN
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    nll_acc: dict[str, float] = collections.defaultdict(float)
    ch_acc: dict[str, float] = collections.defaultdict(float)
    for r in heldout():
        prefix, ans = r["text"].rsplit(sw.ASSIST, 1)
        ans = ans.replace("<|im_end|>", "")
        lang = "indic" if sw.is_indic(ans) else "en"
        p_ids = (
            enc.encode(prefix + sw.ASSIST)
            if swapped
            else base_tok.encode(prefix + sw.ASSIST, add_special_tokens=False)
        )
        a_ids, starts = offsets(ans, enc, base_tok, swapped)
        # same answers for every model: those that fit 2,048 tokens with the original tokenizer
        if len(base_tok.encode(prefix + sw.ASSIST + ans, add_special_tokens=False)) > 2048:
            continue
        ids = p_ids + a_ids
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
        lp = torch.log_softmax(logits[len(p_ids) - 1 : len(ids) - 1], dim=-1)
        tgt = torch.tensor(a_ids, device="cuda")
        nll = (-lp.gather(1, tgt[:, None])[:, 0]).tolist()
        new_chars = set()
        for m in sw.WORD.finditer(ans):
            if (m.group(1) + m.group(2)) in enc.new:
                new_chars.update(range(m.start(), m.end()))
        for x, st in zip(nll, starts, strict=True):
            kind = "new" if st in new_chars else "other"
            nll_acc[f"{lang}|all"] += x
            nll_acc[f"{lang}|{kind}"] += x
        ch_acc[f"{lang}|all"] += len(ans)
        ch_acc[f"{lang}|new"] += len(new_chars)
        ch_acc[f"{lang}|other"] += len(ans) - len(new_chars)
        ch_acc[f"{lang}|n"] += 1
    res: dict = {k: nll_acc[k] / max(1.0, ch_acc[k]) for k in sorted(nll_acc)}
    res["chars"] = dict(sorted(ch_acc.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"probe_loss_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(tag, {k: round(v, 4) for k, v in res.items() if k != "chars"}, res["chars"], flush=True)


def run_coverage() -> None:
    enc, _, _ = sw.load_encoder()
    seen: collections.Counter[int] = collections.Counter()
    for r in ordered_data()[:TRAINED_ROWS]:
        ans = r["text"].rsplit(sw.ASSIST, 1)[1]
        seen.update(t for t in enc.encode(ans) if t >= enc.v0)
    use: collections.Counter[int] = collections.Counter()
    for r in heldout():
        ans = r["text"].rsplit(sw.ASSIST, 1)[1]
        use.update(t for t in enc.encode(ans) if t >= enc.v0)
    tot = sum(use.values())
    bands = {"never seen": 0, "seen 1-9x": 0, "seen 10-99x": 0, "seen 100x+": 0}
    for t, c in use.items():
        s = seen[t]
        key = (
            "never seen"
            if s == 0
            else "seen 1-9x"
            if s < 10
            else "seen 10-99x"
            if s < 100
            else "seen 100x+"
        )
        bands[key] += c
    res = {
        "new_token_types_seen_in_training": sum(
            1 for t in range(enc.v0, enc.v0 + len(enc.new)) if seen[t]
        ),
        "new_token_types_total": len(enc.new),
        "heldout_new_token_uses_by_training_frequency": {
            k: round(v / max(1, tot), 3) for k, v in bands.items()
        },
    }
    (OUT / "probe_coverage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "loss":
        run_loss(sys.argv[2], sys.argv[3])
    else:
        run_coverage()

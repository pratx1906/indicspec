"""D-047: head A (samal92 redhat-vocab EAGLE-3) on Qwen3-8B with ahlag's prompts.

Measures vLLM's acceptance counters and keeps the exact output tokens, so the oracle ceiling
can be computed on the same text. Settings as ahlag's accept.py: in-language "continue this
text" instruction + FLORES devtest sentence, chat template, thinking off, greedy, 128 new
tokens, K=3. N prompts per language (default 500).

    FLORES_DEVTEST=<flores200_dataset/devtest> [IGNORE_EOS=1] [LANGS=ja,zh-Hans] \\
        python scripts/d047_spec_run.py 500
"""

import glob
import json
import os
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

H = Path(__file__).resolve().parents[1] / "results/raw/d047_l4_validation"
CODES = {
    "en": "eng_Latn",
    "zh-Hans": "zho_Hans",
    "zh-Hant": "zho_Hant",
    "ja": "jpn_Jpan",
    "th": "tha_Thai",
}
LANGS = {
    "en": "Write a short paragraph that continues the following text.",
    "zh-Hans": "请续写下面这段文字，写一小段。",
    "zh-Hant": "請續寫下面這段文字，寫一小段。",
    "ja": "次の文章の続きを短い段落で書いてください。",
    "th": "เขียนย่อหน้าสั้น ๆ ที่ต่อจากข้อความต่อไปนี้",
}


def counters(llm):
    out = {}
    for m in llm.get_metrics():
        if not m.name.startswith("vllm:spec_decode"):
            continue
        if hasattr(m, "values"):  # per-position vector
            for i, v in enumerate(m.values):
                out[f"{m.name}[{i}]"] = v
        elif hasattr(m, "value"):
            out[m.name] = m.value
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    head = sys.argv[2] if len(sys.argv) > 2 else "samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab"
    model = glob.glob(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/")
    )[0]
    llm = LLM(
        model=model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        max_num_seqs=16,
        disable_log_stats=False,
        speculative_config={"method": "eagle3", "model": head, "num_speculative_tokens": 3},
    )
    ignore = os.environ.get("IGNORE_EOS") == "1"
    sp = SamplingParams(temperature=0, max_tokens=128, ignore_eos=ignore)
    langs = os.environ.get("LANGS")
    todo = {k: LANGS[k] for k in langs.split(",")} if langs else LANGS
    res_all = {}
    for lang, instr in todo.items():
        devtest = Path(os.environ["FLORES_DEVTEST"]) / f"{CODES[lang]}.devtest"
        sents = devtest.read_text(encoding="utf-8").splitlines()[:n]
        msgs = [[{"role": "user", "content": f"{instr}\n\n{s}"}] for s in sents]
        before = counters(llm)
        res = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        after = counters(llm)
        d = {k: after[k] - before.get(k, 0) for k in after}
        drafts = d.get("vllm:spec_decode_num_drafts", 0)
        acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
        per_pos = [d[k] / drafts for k in sorted(d) if "per_pos" in k] if drafts else []
        res_all[lang] = {
            "counters": d,
            "tau": 1 + acc / drafts if drafts else None,
            "per_pos": per_pos,
            "token_ids": [list(r.outputs[0].token_ids) for r in res],
        }
        print(
            f"{lang:8} n={len(res)} drafts={drafts:.0f} tau={res_all[lang]['tau']:.3f} "
            f"per_pos={[round(p, 4) for p in per_pos]}",
            flush=True,
        )
    tag = "headA_spec_run" + ("_ignoreeos" if ignore else "")
    (H / f"{tag}_{n}.json").write_text(json.dumps(res_all, ensure_ascii=False))
    print("saved")


if __name__ == "__main__":
    main()

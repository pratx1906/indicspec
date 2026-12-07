"""D-046: can public EAGLE-3 heads draft Indian languages? (CPU only, no head weights downloaded)

For each head, the draft vocabulary (`d2t`) is read with HTTP range reads: the safetensors
header and the d2t byte range, or the d2t storage inside a pytorch_model.bin zip. Only the
target's tokenizer files are downloaded. Coverage, ceiling ratio and token cost come from
vLLM's `vllm bench draft-coverage` module (vllm-project/vllm#72257); pass its file with
--draft-coverage if your vLLM does not have it yet.

    python scripts/d046_head_survey.py --draft-coverage <vllm>/vllm/benchmarks/draft_coverage.py \
        --out results/tables/d046_head_survey.json

Text: IndicSpec-Bench parallel FLORES passages (data/bench, 220 per language), k=3.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from indicspec.tokens.taxcheck import bench_texts  # noqa: E402

LANGS = ["en", "hi", "ta", "te", "kn", "ml"]
TOK_PATTERNS = ["tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt", "config.json"]
LLAMA = "unsloth/Llama-3.1-8B-Instruct"  # ungated copy of the meta-llama tokenizer (128,256 tokens)

# head -> target whose tokenizer is used (None: the verifier named in speculators_config)
PRUNED = {
    "RedHatAI/Qwen3-8B-speculator.eagle3": None,
    "RedHatAI/Qwen3-14B-speculator.eagle3": None,
    "RedHatAI/Qwen3-32B-speculator.eagle3": None,
    "RedHatAI/Qwen3-30B-A3B-Instruct-2507-speculator.eagle3": None,
    "RedHatAI/Qwen3-235B-A22B-Instruct-2507-speculator.eagle3": None,
    "AngelSlim/Qwen3-1.7B_eagle3": "Qwen/Qwen3-1.7B",
    "AngelSlim/Qwen3-4B_eagle3": "Qwen/Qwen3-4B",
    "AngelSlim/Qwen3-8B_eagle3": "Qwen/Qwen3-8B",
    "Tengyunw/qwen3_8b_eagle3": "Qwen/Qwen3-8B",
    "naver-ai/EAGLE3-Qwen3-8B": "Qwen/Qwen3-8B",
    "Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh": "Qwen/Qwen3-8B",
    "samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab": None,
    "samal92/Qwen3-8B-eagle3-multilingual-language-vocab": None,
    "thoughtworks/Qwen2.5-7B-Instruct-Eagle3": "Qwen/Qwen2.5-7B-Instruct",
    "RedHatAI/gemma-4-31B-it-speculator.eagle3": None,
    "RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3": None,
    "RedHatAI/gpt-oss-20b-speculator.eagle3": None,
    "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3": LLAMA,
    "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B": LLAMA,
    "lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge": LLAMA,
    "gabmerlo/salamandra-7b-eagle3-alia": None,
    "llm-jp/llm-jp-4.1-8b-thinking-eagle3": "llm-jp/llm-jp-4.1-8b-thinking",
}
FULL_VOCAB = [  # no d2t, or an identity d2t: draft over the whole target vocabulary
    "nvidia/gpt-oss-120b-Eagle3-short-context",
    "nvidia/Llama-3.3-70B-Instruct-Eagle3",
    "nvidia/Qwen3-235B-A22B-Eagle3",
    "Inferact/MiniMax-M3-EAGLE3",
    "skt/A.X-K2-EAGLE3",
    "deepseek-ai/eagle3_qwen3_8b_ttt7",
    "deepseek-ai/eagle3_gemma4_12b_ttt7",
    "sulabhkatiyar/eagle3-sarvam-30b",
]
INT = {"I64": ("q", 8), "I32": ("i", 4), "LongStorage": ("q", 8), "IntStorage": ("i", 4)}


def d2t_from_safetensors(fs, path):
    with fs.open(path, "rb", block_size=0) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        key = next((k for k in header if k.split(".")[-1] == "d2t"), None)
        if key is None:
            return None
        s, e = header[key]["data_offsets"]
        f.seek(8 + n + s)
        fmt, size = INT[header[key]["dtype"]]
        raw = f.read(e - s)
        return list(struct.unpack(f"<{len(raw) // size}{fmt}", raw))


class _Ref:
    def __init__(self, kind, key):
        self.kind, self.key = kind, key


class _Unpickler(pickle.Unpickler):
    """Reads a torch.save structure without torch: records where each tensor's storage lives."""

    def find_class(self, mod, name):
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return lambda storage, offset, size, *a: {
                "ref": storage,
                "offset": offset,
                "size": size,
            }
        if name == "OrderedDict":
            return collections.OrderedDict
        if name.endswith("Storage"):
            return name
        return lambda *a, **k: None

    def persistent_load(self, pid):
        return _Ref(pid[1] if isinstance(pid[1], str) else str(pid[1]), pid[2])


def d2t_from_bin(fs, path):
    with fs.open(path, "rb", block_size=1 << 20) as f:
        z = zipfile.ZipFile(f)
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        obj = _Unpickler(z.open(pkl)).load()
        key = next((k for k in obj if k.split(".")[-1] == "d2t"), None)
        if key is None:
            return None
        t = obj[key]
        fmt, size = INT[t["ref"].kind]
        raw = z.read(f"{pkl[: -len('data.pkl')]}data/{t['ref'].key}")
        n = 1
        for s in t["size"]:
            n *= s
        return list(struct.unpack(f"<{len(raw) // size}{fmt}", raw))[t["offset"] : t["offset"] + n]


def read_head(api, fs, repo):
    files = [s.rfilename for s in api.model_info(repo).siblings]
    config = json.loads(fs.read_text(f"{repo}/config.json")) if "config.json" in files else {}
    d2t = None
    for f in sorted(f for f in files if f.endswith(".safetensors")):
        if (d2t := d2t_from_safetensors(fs, f"{repo}/{f}")) is not None:
            break
    if d2t is None and "pytorch_model.bin" in files:
        d2t = d2t_from_bin(fs, f"{repo}/pytorch_model.bin")
    return config, d2t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draft-coverage", type=Path, help="path to vllm/benchmarks/draft_coverage.py")
    ap.add_argument("--bench", type=Path, default=REPO / "data/bench")
    ap.add_argument("--out", type=Path, default=REPO / "results/tables/d046_head_survey.json")
    a = ap.parse_args()
    if a.draft_coverage:
        spec = importlib.util.spec_from_file_location(
            "vllm.benchmarks.draft_coverage", a.draft_coverage
        )
        dc = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = dc
        spec.loader.exec_module(dc)
    else:
        from vllm.benchmarks import draft_coverage as dc
    from huggingface_hub import HfApi, HfFileSystem, snapshot_download
    from transformers import AutoTokenizer

    api, fs = HfApi(), HfFileSystem()
    texts = bench_texts(a.bench)
    tokenizers: dict[str, dict] = {}

    def target_info(repo):
        if repo not in tokenizers:
            tok = AutoTokenizer.from_pretrained(
                snapshot_download(repo, allow_patterns=TOK_PATTERNS)
            )
            vocab = tok.get_vocab()
            raw = dc.vocab_bytes(vocab)
            tokenizers[repo] = {
                "size": len(vocab),
                "starts": {i for i, b in raw.items() if dc.is_char_start(b)},
                "single": {i for i, b in raw.items() if len(b) == 1},
                "seqs": {
                    lang: [tok.encode(s, add_special_tokens=False) for s in texts[lang].values()]
                    for lang in LANGS
                },
            }
        return tokenizers[repo]

    rows = []
    for head, target in PRUNED.items():
        config, d2t = read_head(api, fs, head)
        target = target or ((config.get("speculators_config") or {}).get("verifier") or {}).get(
            "name_or_path"
        )
        t = target_info(target)
        draft_ids = dc.draft_target_ids(d2t)
        assert max(draft_ids) < t["size"], head
        rows.append(
            {
                "head": head,
                "target": target,
                "draft_vocab": len(draft_ids),
                "target_vocab": t["size"],
                "d2t_sha1": hashlib.sha1(json.dumps(d2t).encode()).hexdigest()[:10],
                "declared_languages": dc.declared_languages(config),
                "results": {
                    lang: dc.coverage_report(
                        t["seqs"][lang], draft_ids, t["starts"], t["single"], 3
                    )
                    for lang in LANGS
                },
            }
        )
        print(
            f"{head:58} "
            + "  ".join(f"{g} {rows[-1]['results'][g]['ceiling_ratio']:.2f}" for g in LANGS),
            flush=True,
        )
    full = []
    for head in FULL_VOCAB:
        config, d2t = read_head(api, fs, head)
        identity = d2t is not None and not any(d2t)
        full.append(
            {"head": head, "d2t": "identity" if identity else ("none" if d2t is None else "pruned")}
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "k": 3,
                "text": "data/bench FLORES passages (220 per language)",
                "pruned": rows,
                "full_vocabulary": full,
            },
            indent=1,
        )
    )
    print("full-vocabulary heads:", full)
    return 0


if __name__ == "__main__":
    sys.exit(main())

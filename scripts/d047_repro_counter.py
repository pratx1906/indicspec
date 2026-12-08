from vllm import LLM, SamplingParams


def report(llm, outs, before, label):
    m = {
        x.name.split(":")[1]: x.value
        for x in llm.get_metrics()
        if x.name.startswith("vllm:spec_decode_num") and "per_pos" not in x.name
    }
    d = {k: v - before.get(k, 0) for k, v in m.items()}
    returned = sum(len(o.outputs[0].token_ids) for o in outs)
    # per request: 1 token from prefill, then per verification step 1 sampled + accepted drafts
    implied = len(outs) + d["spec_decode_num_drafts"] + d["spec_decode_num_accepted_tokens"]
    print(
        f"{label}: finish={sorted({o.outputs[0].finish_reason for o in outs})} "
        f"returned {returned}, implied by counters {implied:.0f}, "
        f"excess {implied - returned:.0f} ({(implied - returned) / len(outs):.2f}/request)"
    )
    return m


def main():
    llm = LLM(
        "Qwen/Qwen3-4B",
        max_model_len=1024,
        max_num_seqs=8,
        disable_log_stats=False,
        speculative_config={
            "method": "draft_model",
            "model": "Qwen/Qwen3-0.6B",
            "num_speculative_tokens": 3,
        },
    )
    things = ["a cat", "rain", "the moon", "bread", "a river", "music", "a chair", "snow"]
    qs = [f"In one short sentence, what is {x}?" for x in things] * 4
    sp = SamplingParams(temperature=0, max_tokens=256)
    outs = llm.chat(
        [[{"role": "user", "content": q}] for q in qs],
        sp,
        chat_template_kwargs={"enable_thinking": False},
    )
    m = report(llm, outs, {}, "stop on EOS")
    report(llm, llm.generate(qs, sp), m, "stop at max_tokens")


if __name__ == "__main__":
    main()

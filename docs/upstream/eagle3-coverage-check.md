# [Feature]: warn when an EAGLE-3 draft vocabulary cannot draft the served language

**Draft, not posted.** Targets: vLLM (speculative config load), vLLM Speculators / SpecForge (training-time
vocabulary selection).

## Problem

EAGLE-3 heads draft over a pruned vocabulary (`d2t`, typically 32k of the target's 151k tokens). If a language's
text needs tokens outside it, the head can never draft through them. On Qwen3-8B, two public heads cover almost
none of the tokens that start a Tamil, Telugu, Kannada or Malayalam character, so even a perfect drafter would
be capped near 1.5-1.7 tokens per step against ~4 for a full vocabulary (k=3). Measured acceptance matches
(τ 1.10-1.25, about 1.0× speed). Nothing warns the user.

## Proposal

A small check, at load time or as a CLI, that reports for a sample of the user's text: token coverage,
character-start coverage, and the oracle ceiling vs full vocabulary, and warns when the ceiling is below half
the full-vocabulary one. For training tools: build the draft vocabulary from text in every language the head
will serve.

## Reference implementation

`python -m indicspec.tokens.speccheck --target <Qwen3-8B dir> --drafter <EAGLE-3 head dir>` (repo
github.com/pratx1906/indicspec). Output on the 220 FLORES-200 devtest passages per language (about 4 sentences each), k=3:

| head | lang | token coverage | char-start coverage | ceiling (full vocab 3.99) |
|---|---|---|---|---|
| RedHatAI/Qwen3-8B-speculator.eagle3 | ta / te / kn / ml | 31.5-39.9% | 0.0-0.1% | 1.45-1.66 |
| RedHatAI/Qwen3-8B-speculator.eagle3 | hi / en | 79.9% / 93.3% | 71.6% / 50.0% | 2.90 / 3.55 |
| SwitchXDDD/multilingual-eagle3-qwen3-8b | ta / te / kn / ml | 38.0-42.8% | 0.0-6.2% | 1.60-1.74 |
| SwitchXDDD/multilingual-eagle3-qwen3-8b | hi / en | 100% / 98.2% | 100% / 80.0% | 3.98 / 3.82 |

Related: SwitchXDDD's head (built for Hindi/Gujarati) fixes Hindi completely and does not transfer to
Dravidian scripts; SPEED-Bench reports ~22% of multilingual target tokens missing from pruned vocabularies.

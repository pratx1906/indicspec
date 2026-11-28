from indicspec.analysis.replay_lookup import ngram_rule, replay, word_rule


def test_ngram_rule_rightmost_longest_and_padding():
    ctx = [1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3]
    # longest suffix [1,2,3] occurs at 0 and 4; rightmost is 4 -> next tokens 7, 1, 2, 3
    assert ngram_rule(2, 5, 4)(ctx) == [7, 1, 2, 3]
    # fewer than k tokens after the match are padded with the last token
    assert ngram_rule(2, 5, 6)([5, 6, 8, 5, 6]) == [8, 5, 6, 6, 6, 6]
    # no match: k copies of the last token
    assert ngram_rule(2, 5, 3)([1, 2, 3]) == [3, 3, 3]


def test_replay_counts_prefix_matches_and_bonus_token():
    prompt = [10, 11, 12, 13]
    output = [10, 11, 12, 13, 99]
    acc, steps, drafted = replay(prompt, output, ngram_rule(2, 5, 4))
    assert acc + steps == len(output) - 1  # every token after the first is produced by some step
    assert steps < len(output) - 1  # copying the prompt gets several tokens per step
    assert drafted == 4 * steps


def test_word_rule_uses_word_start_and_falls_back():
    ws = [False] * 100
    ws[50] = True  # token 50 starts a word
    ctx = [50, 1, 2, 7, 8, 50, 1, 2]
    assert word_rule(1, 2, ws)(ctx) == [7, 8]
    assert word_rule(1, 2, [False] * 100)([1, 2, 3, 1, 2]) == ngram_rule(2, 5, 2)([1, 2, 3, 1, 2])

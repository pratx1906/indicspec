import random
from collections import Counter

import pytest

from indicspec.harness.sampling_test import (
    END,
    _arm_spec,
    chi2_stat,
    holm,
    pooled_table,
    position_counts,
    tv_distance,
)


def test_position_counts_marks_finished_sequences():
    c = position_counts([[1, 2], [1]], 3)
    assert c[0] == Counter({1: 2})
    assert c[1] == Counter({2: 1, END: 1})
    assert c[2] == Counter({END: 2})


def test_pooled_table_pools_rare_tokens():
    a = Counter({1: 50, 2: 3, 3: 2})
    b = Counter({1: 40, 2: 4, 4: 1})
    assert pooled_table(a, b, min_count=10) == [[50, 5], [40, 5]]


def test_chi2_identical_rows_is_zero_and_single_category_has_no_df():
    assert chi2_stat([[10, 20], [10, 20]]) == (0.0, 1)
    assert chi2_stat([[30], [30]]) == (0.0, 0)


def test_chi2_known_value():
    stat, df = chi2_stat([[20, 30], [30, 20]])
    assert df == 1
    assert stat == pytest.approx(4.0)


def test_tv_distance():
    assert tv_distance(Counter({1: 5, 2: 5}), Counter({1: 10})) == pytest.approx(0.5)
    assert tv_distance(Counter({1: 3}), Counter({1: 7})) == 0.0


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03], alpha=0.05) == [True, False, False]
    assert holm([0.001, 0.02, 0.04], alpha=0.05) == [True, True, True]
    assert holm([0.5], alpha=0.05) == [False]


def test_arm_spec():
    assert _arm_spec("A5:15") == ("A5", {"num_speculative_tokens": 15})
    assert _arm_spec("A0b") == ("A0b", None)


def test_compare_passes_same_distribution_and_flags_shifted():
    pytest.importorskip("scipy")
    from indicspec.harness.sampling_test import compare

    rng = random.Random(0)

    def draw(p):
        return [[rng.choices([1, 2, 3], weights=p)[0] for _ in range(4)] for _ in range(800)]

    base = {"x": draw([0.5, 0.3, 0.2])}
    same = compare(base, {"x": draw([0.5, 0.3, 0.2])}, 4)
    assert same["pass"]
    shifted = compare(base, {"x": draw([0.3, 0.3, 0.4])}, 4)
    assert not shifted["pass"]
    assert shifted["max_tv"] > 0.1


def test_with_numerics_swaps_dtype_and_disables_prefix_cache():
    from indicspec.harness.sampling_test import with_numerics
    from indicspec.harness.server import LaunchPlan

    plan = LaunchPlan(
        "vllm", "A0", ["vllm", "serve", "m", "--dtype", "bfloat16"], {}, 8100, "m", None
    )
    out = with_numerics(plan, "float32", prefix_cache=False)
    assert out.cmd == ["vllm", "serve", "m", "--dtype", "float32", "--no-enable-prefix-caching"]
    assert plan.cmd[-1] == "bfloat16"


def test_compare_joint_null_rate_and_power():
    np = pytest.importorskip("numpy")
    from indicspec.harness.sampling_test import compare_joint

    rng = np.random.default_rng(0)

    def draw(p):
        return [[int(x) for x in rng.choice([1, 2, 3], size=3, p=p)] for _ in range(400)]

    def pair(pa, pb):
        return {"x": draw(pa), "y": draw([0.6, 0.2, 0.2])}, {
            "x": draw(pb),
            "y": draw([0.6, 0.2, 0.2]),
        }

    null_pass = [
        compare_joint(*pair([0.5, 0.3, 0.2], [0.5, 0.3, 0.2]), n_perm=200, seed=i)["pass"]
        for i in range(20)
    ]
    assert sum(null_pass) >= 16  # nominal family-wise error about 5-6%
    shifted = compare_joint(*pair([0.5, 0.3, 0.2], [0.3, 0.3, 0.4]), n_perm=200)
    assert not shifted["pass"]
    assert shifted["n_holm_rejected"] >= 1


def test_joint_codes_pools_rare_outcomes():
    pytest.importorskip("numpy")
    from indicspec.harness.sampling_test import _joint_codes

    a = [[1, 2]] * 20 + [[9]]
    b = [[1, 2]] * 20 + [[8, 8]]
    xa, xb = _joint_codes(a, b, k=2, min_count=10)
    # two rare outcomes (2 sequences) are too few to stand alone and merge into the kept outcome
    assert set(xa.tolist()) | set(xb.tolist()) == {0}

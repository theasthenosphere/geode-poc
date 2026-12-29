#!/usr/bin/env python3
"""Validate arithmetic and bounds in the published aggregate GEODE observations.

This checker is stdlib-only. It does NOT reproduce a training run, validate a
private checkpoint, infer model capability, or train on held evaluation data.
"""
import json
import math
from pathlib import Path

p = Path(__file__).with_name("observations.json")
s = json.loads(p.read_text(encoding="utf-8"))["studies"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(k, n, label):
    require(isinstance(k, int) and isinstance(n, int) and 0 <= k <= n,
            f"invalid count: {label}")


def pct_reduction(old, new):
    require(old > 0 and new >= 0, "invalid reduction inputs")
    return 100 * (old - new) / old


r = s["reasoning_control"]
for key in ("exact_at_base", "growth_exact", "matched_exact",
            "constant_answer_exact", "growth_numeric_with_stop",
            "matched_numeric_with_stop"):
    count(r[key], r["sealed_n"], key)
require(r["growth_exact"] == r["matched_exact"] < r["constant_answer_exact"],
        "reasoning comparison inconsistent")

c = s["collapse"]
count(c["large_bank_pre_fit"], c["n_fit"], "pre fit")
count(c["large_bank_pre_dev"], c["n_dev"], "pre dev")
count(c["large_bank_collapsed_fit"], c["n_fit"], "collapse fit")
count(c["large_bank_collapsed_dev"], c["n_dev"], "collapse dev")
require(c["large_bank_pre_step"] < c["first_loss_gt5"]
        < c["first_grad_norm_gt1e6"] < c["first_clip_overflow"]
        <= c["large_bank_collapsed_step"] < c["corrected_final_step"],
        "collapse order inconsistent")
require(math.isfinite(c["finite_fp64_norm_at_overflow"]), "norm not finite")
for a in c["matched_512_update_arms"]:
    count(a["fit"], c["n_fit"], a["arm"] + " fit")
    count(a["dev"], c["n_dev"], a["arm"] + " dev")
    count(a["zero_clipped_steps"], 512, a["arm"] + " clips")

m = s["maintenance"]
require(m["old_teacher_targets_dense"] == 4 * m["old_teacher_targets_sparse"],
        "teacher budget ratio mismatch")
for arm in ("dense", "sparse"):
    count(m["original_exact_" + arm], m["original_n"], "original " + arm)
    count(m["width_exact_" + arm], m["width_n"], "width " + arm)

t = s["carry_topology"]
require(t["represented_n"] == t["represented_paths"] * t["families_per_path"]
        and t["held_n"] == len(t["held_paths"]) * t["families_per_path"]
        and t["represented_n"] + t["held_n"] == t["families"],
        "carry panel denominator mismatch")
count(t["represented_exact"], t["represented_n"], "represented")
count(t["held_exact"], t["held_n"], "held")

g = s["matched_coverage"]
require(g["common_families"] + g["contrast_families"] == g["fresh_families_each"],
        "coverage pairing count mismatch")
for point in ("step2048", "step8192"):
    for arm in ("control", "diverse"):
        count(g[point][arm + "_three_digit_exact"], g["held_three_digit_n"],
              point + " " + arm + " three")
        count(g[point][arm + "_four_digit_exact"], g["fresh_four_digit_n"],
              point + " " + arm + " four")

b = s["probe"]
count(b["diverse8192_exact"], b["diverse8192_exact_n"], "probe free exact")
require(0 <= b["permuted_max"] <= 1 and 0 <= b["diverse8192_carry_joint"] <= 1,
        "probe rate out of bounds")
p = s["projection"]
o = s["ongoing"]
require(o["sampled_last_step"] < o["total_target_updates"] and not o["completion"],
        "ongoing experiment incorrectly marked finished")
require(o["direct_answer_targets_sampled"] == 40 * o["sampled_last_step"],
        "ongoing target count mismatch")

print("Reported aggregate checks passed (not a model reproduction).")
print("Old KL reduction (%):", {k: round(pct_reduction(*v), 2)
                                  for k, v in p["old_kl"].items()})
print("Old teacher-target reduction (%):", round(pct_reduction(
    m["old_teacher_targets_dense"], m["old_teacher_targets_sparse"]), 2))
print("Held carry CE reduction at 2048 (%):", round(pct_reduction(
    g["step2048"]["control_three_digit_ce"],
    g["step2048"]["diverse_three_digit_ce"]), 2))
print("Diverse 8192 exact answer (%):", round(100 * b["diverse8192_exact"]
                                             / b["diverse8192_exact_n"], 2))
print("Diverse 8192 decoded carry (%):", round(100 * b["diverse8192_carry_joint"], 2))
print("Uniform trajectory horizon sampled (%):", round(100 * o["sampled_last_step"]
                                                      / o["total_target_updates"], 2))

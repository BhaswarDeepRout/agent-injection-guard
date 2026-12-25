"""The numbers in the README are the ones in the saved results."""
import json

from evalsets import REPO

README = (REPO / "README.md").read_text(encoding="utf-8")
FINAL = json.loads((REPO / "results/final.json").read_text(encoding="utf-8"))
ROWS = {"**Our Model A**": "Model A", "Our Model B": "Model B", "Horizon-Labs, `af3c52e6a9d8`": "horizon_af3c52e6", "Horizon-Labs, `ada120c45cc8`": "horizon_ada120c4",
        "Prompt Guard 2 (22M)": "promptguard2_22m", "Prompt Guard 2 (86M)": "promptguard2_86m", "Sheltron": "sheltron", "PIGuard": "piguard"}


def pc(x):
    return f"{100 * x:.1f}"


def test_main_table():
    for start, d in ROWS.items():
        row = next(line for line in README.splitlines() if line.startswith(f"| {start}"))
        r = FINAL["detectors"][d]
        want = [*(pc(r["detection"][b]["value"]) for b in ("agentdojo", "tau", "bipia")), pc(r["worst_of_three"]["value"])]
        assert [c.strip() for c in row.split("|")[2:6]] == want, d


def test_the_result_is_stated_as_it_is():
    t = FINAL["headline"]["paired_test"]
    assert FINAL["headline"]["success"]["level"] == "not reached" and not t["passed"]
    assert "failed the goal" in README
    assert f"{100 * t['difference']:+.1f} points" in README and f"{100 * t['ci95'][0]:+.1f} to {100 * t['ci95'][1]:+.1f}" in README


def test_other_numbers():
    errors, horizon = (json.loads((REPO / f"results/{f}.json").read_text(encoding="utf-8")) for f in ("error_analysis", "horizon_settings"))
    a, bipia = FINAL["detectors"]["Model A"], horizon["benchmarks"]["bipia"]
    pre = a["pre_set_threshold"]["mean"]
    seeds = [pc(s["bipia"]) for s in a["per_seed"]]
    for text in (f"finds {pc(pre['agentdojo']['detection'])}% on AgentDojo, {pc(pre['tau']['detection'])}% on tau-bench and {pc(pre['bipia']['detection'])}% on BIPIA", f"{seeds[0]}%, {seeds[1]}% and {seeds[2]}% on BIPIA",
                 f"{pc(bipia['as_published'])}%, and the documented way {pc(bipia['documented'])}%", f"{bipia['texts_over_2048_tokens']} long texts", f"misses {errors['tau_missed']['injecagent-base']:.1f}%",
                 f"{pc(FINAL['detectors']['A_no_json_yaml']['worst_of_three']['value'])}% on its worst benchmark"):
        assert text in README, text

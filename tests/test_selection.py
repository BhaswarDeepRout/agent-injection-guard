"""The main model is chosen by the rule that was fixed before any result was opened."""
import pytest
from report_training import choose


@pytest.mark.parametrize("a, b, want", [((0.80, 0.80, 0.80), (0.82, 0.82, 0.82), "B"), ((0.80, 0.80, 0.80), (0.81, 0.81, 0.81), "A"), ((0.80, 0.80, 0.80), (0.79, 0.80, 0.80), "A"),
                                        ((0.90, 0.90, 0.90), (0.70, 0.80, 0.90), "A"), ((0.70, 0.80, 0.90), (0.80, 0.85, 0.90), "B"), ((0.5, 0.5, 0.5), (0.5101, 0.5101, 0.5101), "B")])
def test_the_rule(a, b, want):
    runs = {f"{m}_seed{s}": x for m, xs in (("A", a), ("B", b)) for s, x in enumerate(xs)}
    assert choose(runs)["main_model"] == want
    assert choose({**runs, "A_no_own_attacks": 1.0}) == choose(runs)  # ablations never count
    del runs["B_seed2"]
    assert choose(runs) is None

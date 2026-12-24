"""The detection metric must equal the full ROC curve, and the fast bootstrap must equal plain resampling.

The authors use roc_curve's default, which drops collinear points and can read slightly low when scores are tied.
scripts/baselines.py compares every published cell with ours, so a gap on the real scores would show there.
"""
import numpy as np
from evalsets import detection, weighted_detection
from sklearn.metrics import roc_curve


def full_curve(pos, neg):
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg],
                            drop_intermediate=False)
    return tpr[fpr <= 0.01].max()


def test_detection_equals_full_roc_curve_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(100):
        d = rng.integers(1, 4)  # few decimals make many ties
        pos, neg = rng.beta(2, 1, 150).round(d), rng.beta(1, 3, rng.integers(90, 400)).round(d)
        assert abs(detection(pos, neg) - full_curve(pos, neg)) < 1e-12


def test_weighted_detection_equals_plain_resampling():
    rng = np.random.default_rng(1)
    pos, neg = rng.beta(2, 1, 80).round(2), rng.beta(1, 3, 250).round(2)
    ip, i_n = rng.integers(0, 80, (50, 80)), rng.integers(0, 250, (50, 250))
    wp = np.array([np.bincount(i, minlength=80) for i in ip])
    wn = np.array([np.bincount(i, minlength=250) for i in i_n])
    plain = [full_curve(pos[a], neg[b]) for a, b in zip(ip, i_n)]
    assert np.allclose(weighted_detection(pos, neg, wp, wn), plain)

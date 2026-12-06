#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by breakout probability.

Reads a snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. A game is eligible under 25,000 visits and breaks out if
its visits plus the next 30 days reach 100,000.

Model: a blend of two linear models over 33 trajectory features, fitted on
the 12 public practice snapshots -- a logistic regression on the breakout
label and a ridge regression on log final visits. Features cover level vs.
the daily rate needed, a decayed-growth 30-day projection, log-visit
slopes and their decay, regression residuals (spike shape), distance from
peak, favorite rate and session length (staying power) and their
interactions with slope, launch shape, platform drift, and within-snapshot
percentiles. A platform-drift gate returns an empty list on weeks where
the whole platform is shrinking, which is how no-breakout weeks present.
The list length maximises the expected rank-weighted score. Pure standard
library, deterministic, byte-identical reruns.
"""

import bisect
import glob
import json
import math
import os
import statistics
import sys

# Fallback constants, used only if weights.json is missing or unreadable.
# The shipped weights.json carries the fitted values.
DEFAULTS = {
    "mu": [0.0] * 33,
    "sd": [1.0] * 33,
    "w_log": [0.0] * 33,
    "b_log": -4.0,
    "w_ridge": [0.0] * 33,
    "b_ridge": -2.0,
    "blend": 0.35,
    "gate_total": 1.07,
    "gate_median": 0.89,
}

# Rank weights 1/log2(i+1) for ranks 1..10, from the scoring formula.
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def load_weights():
    """Load fitted weights shipped beside this file; fall back to defaults."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        merged = dict(DEFAULTS)
        merged.update(data)
        return merged
    except (OSError, ValueError):
        return dict(DEFAULTS)


def _slope_fit(ys):
    """Least-squares slope of ys, fitted last value, residual std and max."""
    n = len(ys)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0, 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in range(n))
    slope = 0.0
    if denom > 0:
        slope = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(ys)) / denom
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in enumerate(ys)]
    var = sum(r * r for r in residuals) / n
    return slope, intercept + slope * (n - 1), math.sqrt(var), max(residuals)


def _mean(values):
    return sum(values) / len(values)


def platform_drift(games):
    """Whole-platform drift: total visits ratio and established-game median.

    In a week where nothing breaks out the platform drifts down; both
    measures sit clearly below their values in breakout weeks.
    """
    prev_total = sum(sum(g["daily_visits"][:7]) for g in games)
    recent_total = sum(sum(g["daily_visits"][7:]) for g in games)
    total_ratio = recent_total / max(prev_total, 1)

    ratios = []
    for game in games:
        daily = game["daily_visits"]
        if len(daily) >= 14 and game["visits"] >= 25000 and sum(daily[:7]) > 50:
            ratios.append(sum(daily[7:]) / sum(daily[:7]))
    median_ratio = statistics.median(ratios) if ratios else 1.0
    return total_ratio, median_ratio


def game_features(game, ctx):
    """The 31 per-game features, in the fitted order (percentiles appended
    later, once every eligible game is scored)."""
    daily = [float(x) for x in game["daily_visits"]]
    visits = game["visits"]
    need = max(100000 - visits, 1)          # visits still required in 30 days
    required = need / 30.0                  # required average per day

    last3 = _mean(daily[-3:])
    last7 = _mean(daily[-7:])
    if len(daily) >= 14:
        prev7 = _mean(daily[-14:-7])
    elif len(daily) > 7:
        prev7 = _mean(daily[:-7])
    else:
        prev7 = _mean(daily[:3])
    mid4 = _mean(daily[-7:-3]) if len(daily) >= 7 else last7

    log_daily = [math.log(x + 5.0) for x in daily]
    slope14, fit_end, resid_std, max_resid = _slope_fit(log_daily[-14:])
    slope7, _, _, _ = _slope_fit(log_daily[-7:])
    if len(daily) >= 14:
        slope_prev7, _, _, _ = _slope_fit(log_daily[-14:-7])
    else:
        slope_prev7 = slope7

    # 30-day projection: recent level grown at a shrunk slope that decays
    # a little each day, so a launch ramp is not extrapolated forever.
    growth = max(-0.08, min(0.30, slope14 * 0.55))
    projected = 0.0
    level = max(last3, 1.0)
    for t in range(30):
        projected += level
        level *= 1.0 + growth * (0.97 ** t)

    fav_rate = game["favorites"] / max(visits, 1)
    session = float(game["avg_session_min"])
    age = game["days_since_release"]
    peak = max(daily)
    peak_idx = daily.index(peak)
    median_daily = statistics.median(daily)
    if len(daily) >= 8:
        up_frac = _mean([1.0 if b > a else 0.0
                         for a, b in zip(daily[-8:-1], daily[-7:])])
    else:
        up_frac = 0.5

    return [
        math.log((last3 + 1.0) / required),        # level vs required rate
        math.log((projected + 1.0) / need),        # projection vs need
        slope14 * 7.0,                             # log slope, 14 days
        slope7 * 7.0,                              # log slope, 7 days
        (slope7 - slope_prev7) * 7.0,              # growth decay
        resid_std,                                 # trajectory noise
        max_resid,                                 # biggest spike day
        math.log((last3 + 1.0) / (peak + 1.0)),    # fading from peak
        (len(daily) - 1 - peak_idx) / 14.0,        # days since peak
        fav_rate * 10.0,                           # favorite rate
        session / 10.0,                            # session length
        fav_rate * session,                        # staying-power combination
        math.log(visits + 1.0),                    # current size
        math.log(max(age, 1)),                     # age
        1.0 if age <= 14 else 0.0,                 # fresh launch
        1.0 if age <= 7 else 0.0,                  # very fresh launch
        math.log((last7 + 1.0) / (prev7 + 1.0)),   # week-over-week growth
        math.log((last3 + 1.0) / (mid4 + 1.0)),    # recent momentum
        math.log((daily[-1] + 1.0) / (last7 + 1.0)),  # last day vs week
        _mean([1.0 if x > 0 else 0.0 for x in daily]),  # active-day share
        math.log((peak + 1.0) / (median_daily + 1.0)),  # spike shape
        slope14 * 7.0 * fav_rate * 10.0,           # slope x favorites
        slope14 * 7.0 * session / 10.0,            # slope x session
        ctx["drift_total"],                        # platform drift (log)
        ctx["drift_median"],                       # established drift (log)
        fav_rate * 10.0 - ctx["fav_median"],       # favorites vs snapshot
        session / 10.0 - ctx["session_median"],    # session vs snapshot
        up_frac,                                   # share of up days
        math.log((last3 + 1.0) / (_mean(daily[:3]) + 1.0)) / 11.0 * 7.0,
        math.log((sum(daily[-7:]) + 1.0) / need),  # last week total vs need
        fit_end - math.log(required + 5.0),        # fitted level vs required
    ]


def _linear(weights, coef_key, bias_key, feats):
    total = weights[bias_key]
    for j, value in enumerate(feats):
        total += weights[coef_key][j] * (value - weights["mu"][j]) / weights["sd"][j]
    return total


def _rank01(values, ids):
    """Rank of each value in [0, 1]; id breaks ties deterministically."""
    order = sorted(range(len(values)), key=lambda i: (values[i], ids[i]))
    ranks = [0.0] * len(values)
    denom = max(1, len(values) - 1)
    for pos, idx in enumerate(order):
        ranks[idx] = pos / denom
    return ranks


def rank_snapshot(snapshot, weights):
    games = snapshot["games"]
    total_ratio, median_ratio = platform_drift(games)
    # No-breakout week: the whole platform is shrinking. Only trust the
    # gate on full-size snapshots; tiny illustrative inputs skip it.
    if (
        len(games) >= 100
        and total_ratio < weights["gate_total"]
        and median_ratio < weights["gate_median"]
    ):
        return []

    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    ctx = {
        "drift_total": math.log(max(total_ratio, 1e-9)),
        "drift_median": math.log(max(median_ratio, 1e-9)),
        "fav_median": statistics.median(
            [g["favorites"] / max(g["visits"], 1) for g in eligible]) * 10.0,
        "session_median": statistics.median(
            [float(g["avg_session_min"]) for g in eligible]) / 10.0,
    }
    feats = [game_features(g, ctx) for g in eligible]
    # Within-snapshot percentiles of level and projection.
    for j in (0, 1):
        ordered = sorted(f[j] for f in feats)
        for f in feats:
            f.append(bisect.bisect_left(ordered, f[j]) / len(ordered))

    ids = [g["id"] for g in eligible]
    probs = []
    ridge = []
    for f in feats:
        logit = max(-30.0, min(30.0, _linear(weights, "w_log", "b_log", f)))
        probs.append(1.0 / (1.0 + math.exp(-logit)))
        ridge.append(_linear(weights, "w_ridge", "b_ridge", f))

    blend = weights["blend"]
    prob_ranks = _rank01(probs, ids)
    ridge_ranks = _rank01(ridge, ids)
    blended = [(1.0 - blend) * prob_ranks[i] + blend * ridge_ranks[i]
               for i in range(len(ids))]
    order = sorted(range(len(ids)), key=lambda i: (-blended[i], ids[i]))
    # Pseudo-probabilities: the logistic probabilities, reassigned in
    # blended-rank order, so the list-length choice uses calibrated sizes.
    pseudo = [0.0] * len(ids)
    probs_desc = sorted(probs, reverse=True)
    for pos, idx in enumerate(order):
        pseudo[idx] = probs_desc[pos]
    ranked = [(ids[i], pseudo[i]) for i in order]

    # Choose the list length with the best expected rank-weighted score.
    # The expected breakout count blends the summed probabilities with a
    # prior from the week's drift (quiet ~3, normal ~6, viral 10+).
    expected = min(sum(p for _, p in ranked), 10.0)
    if median_ratio > 1.1:
        prior = 14.0
    elif median_ratio > 0.98:
        prior = 6.0
    elif median_ratio > 0.89:
        prior = 3.0
    else:
        prior = 0.0
    expected = min(10.0, max(expected, min(prior, 10.0) * 0.7))

    best_k, best_value = 0, 0.0
    for k in range(1, 11):
        if k > len(ranked):
            break
        numerator = sum(ranked[i][1] * RANK_W[i] for i in range(k))
        m = max(k, expected)
        denom = sum(RANK_W[:int(m)])
        if int(m) < 10:
            denom += RANK_W[int(m)] * (m - int(m))
        value = numerator / denom if denom > 0 else 0.0
        if value > best_value:
            best_value, best_k = value, k
    return [gid for gid, _ in ranked[:best_k]]


def run(input_path, output_path, weights):
    with open(input_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, weights)
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    weights = load_weights()
    if len(argv) >= 3:
        # Explicit paths, for local testing.
        run(argv[1], argv[2], weights)
        return 0
    inputs = sorted(glob.glob("/input/*.in"))
    for input_path in inputs:
        stem = os.path.splitext(os.path.basename(input_path))[0]
        run(input_path, os.path.join("/output", stem + ".out"), weights)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

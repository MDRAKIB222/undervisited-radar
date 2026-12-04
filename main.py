#!/usr/bin/env python3
"""Undervisited Radar entry — LOO logistic regression v2, refit on all 12
practice weeks (Mahmud's own model-first test design, TEST_RESULTS.md).

Design: per-game features (level, log-slopes, velocity, favorites share,
session, age, spike flag, decay-ratio, damped exponential projection,
launch flag + launch interactions) feed a regularized logistic regression
(lambda=0.1). Platform drift (total daily visits, last-3/first-3) gates the
no-breakout weeks: drift < 1.08 -> empty list. Otherwise rank eligible
games (visits < 25,000) by breakout probability and take those with
P >= 0.25, up to 10, best first.

Pure Python 3 stdlib only — no numpy, no network, deterministic (ties
broken by game id, so two runs on the same input write identical bytes).
Reads the snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out (argv input/output paths also accepted, for local runs).
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "weights.json")) as _f:
    _W = json.load(_f)
W = _W["w"]          # 20 coefficients: 19 features + intercept
MU = _W["mu"]        # 19 feature means (training weeks)
SD = _W["sd"]        # 19 feature sds (training weeks)
THRESH = 0.25
DRIFT_GATE = 1.08


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])


def logslope(dv):
    xs, ys = [], []
    for i, v in enumerate(dv):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def features(g):
    dv = g["daily_visits"]
    nz = sum(1 for v in dv if v > 0)
    nz7 = [v for v in dv[-7:] if v > 0]
    L = med(nz7) if nz7 else 0
    prior = [v for v in dv[-7:-1] if v > 0]
    base = med(prior) if prior else 0
    spike = 1.0 if (base > 0 and dv[-1] > 3 * base) else 0.0
    sl = logslope(dv)
    sl7 = logslope(dv[-7:])
    sl4 = logslope(dv[-4:])
    vel = (sum(dv[-3:]) / 3) / max(1.0, sum(dv[:3]) / 3)
    vel = min(vel, 20.0)
    favshare = min(g["favorites"] / max(1, g["visits"]), 0.20)
    sess = min(g["avg_session_min"], 40) / 40
    # decay: recent level vs the week's peak (fading spikes score low)
    mx7 = max(dv[-7:]) if any(dv[-7:]) else 0
    decay = (med(dv[-3:]) / mx7) if mx7 > 0 else 0.0
    # damped exponential projection (physics: level x growth)
    r = max(0.0, min(sl, 0.15)) * 0.7
    proj = g["visits"] + (L * (((1 + r) ** 30 - 1) / r) if r > 1e-6 else 30 * L)
    # first nonzero day (launch strength)
    first_nz = next((v for v in dv if v > 0), 0)
    launch = 1.0 if (g["days_since_release"] <= 4 and nz <= 4) else 0.0
    q = (favshare / 0.20) * sess
    return [
        math.log10(L + 1),
        sl, sl7, sl4,
        math.log10(vel + 1),
        favshare, sess,
        math.log(max(1, g["days_since_release"])),
        nz / 14,
        spike,
        math.log10(dv[-1] + 1),
        math.log10(g["visits"] + 1),
        math.log10(L + 1) * max(0.0, sl),
        decay,
        math.log10(proj + 1),
        math.log10(first_nz + 1),
        launch,
        launch * q,
        launch * math.log10(first_nz + 1),
    ]


def platform_vel(games):
    days = [0] * 14
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            days[i] += v
    return (sum(days[-3:]) / 3) / max(1.0, sum(days[:3]) / 3)


def rank(games):
    """Return the ranked list of game ids (at most 10)."""
    if platform_vel(games) < DRIFT_GATE:
        return []
    elig = [g for g in games if g["visits"] < 25000]
    scored = []
    for g in elig:
        x = features(g)
        z = W[-1]
        for xi, mu, sd, wi in zip(x, MU, SD, W[:-1]):
            z += (xi - mu) / sd * wi
        if z >= 0:
            p = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            p = ez / (1.0 + ez)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= THRESH][:10]


def main():
    in_path = out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif os.path.isdir("/input"):
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not ins:
            sys.stderr.write("no .in file under /input\n")
            return 2
        in_path = os.path.join("/input", ins[0])
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", ins[0][:-3] + ".out")
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
    if in_path:
        with open(in_path) as f:
            snap = json.load(f)
    else:
        snap = json.load(sys.stdin)
    text = json.dumps({"ranked": rank(snap["games"])})
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

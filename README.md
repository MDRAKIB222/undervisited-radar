# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500 pot, Top 1 $151). Reads a snapshot of Roblox games from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`.

## Design

A regularized logistic regression (lambda = 0.1) over 19 per-game features:
level, log-slopes (full / 7-day / 4-day), velocity, favorites share, session
length, age, spike flag, decay-ratio, damped exponential projection, launch
flag + launch interactions. Fitted on all 12 practice snapshots
(`weights.json` holds the coefficients and the feature standardization).

A platform-drift gate handles no-breakout weeks: if total daily visits
(last-3 / first-3) is under 1.08, the entry outputs an empty list (which
scores 1 when nothing broke out). Otherwise it ranks eligible games
(visits < 25,000) by breakout probability and takes those with P >= 0.25,
up to 10, best first.

## Verification (local, 2026-12-04)

- Leave-one-week-out on the 12 practice snapshots with this design:
  breakout-week mean 0.553, 4/9 weeks >= 0.6, 8/9 >= 0.4, no-breakout
  weeks 1.00/1.00/1.00.
- All-12-weeks refit, scored with the kit's own node checker:
  11/13 practice cases pass the 0.4 bar (p01 scores 0.00 — its breakouts
  are invisible in the snapshot; ex1 is a 2-game toy example whose bar is
  1.0). Score-weighted dev points 64.8/100.
- Pure-Python entry reproduces the numpy fit's picks on all 12 weeks
  (0/12 mismatches). Two runs write byte-identical output. Each run takes
  ~50–110 ms, far inside the 2 s per-case cap.
- Pure Python 3 stdlib only: no numpy, no network, deterministic.

## Files

- `main.py` — the entry program (Python 3.13 on the grader).
- `weights.json` — fitted coefficients + feature standardization.
- `.makefun/owner.json` — account wallet claim file.

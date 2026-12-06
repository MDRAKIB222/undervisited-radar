# Undervisited Radar

Ranks the eligible games in a snapshot by how likely each is to break out:
under 25,000 visits at the snapshot, and at least 100,000 visits once the
next 30 days are added. It writes at most 10 game ids, likeliest first, or
an empty list when the week looks like one where nothing breaks out.

## How it works

`main.py` is a pure Python 3 standard-library program. For each test it
reads `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`. It is deterministic: the same snapshot always produces
byte-identical output, with game id as the tie-break.

For every eligible game it builds 33 trajectory features from the 14 daily
visit counts and the snapshot fields:

- recent level (last 3 days) against the daily rate needed to reach
  100,000 in 30 days, and a 30-day projection that grows the recent level
  at a shrunk, decaying rate, compared with the visits still needed;
- log-visit slopes over 14 and 7 days and how the slope decays, plus
  regression residuals that expose one-day spikes;
- distance from peak (last 3 days vs. peak day, days since peak);
- favorite rate and average session length, which carry staying power,
  their combination, their distance from the snapshot median, and their
  interactions with slope;
- launch shape: age, fresh-launch flags, active-day and up-day shares,
  week-over-week growth, momentum, and endpoint growth;
- platform drift, and the game's within-snapshot percentiles of level
  and projection.

Two linear models over those features are blended by rank: a logistic
regression on the breakout label (weight 0.65) and a ridge regression on
log final visits (weight 0.35), which uses the richer outcome signal.
Coefficients, feature means and scales, the blend weight, and the
drift-gate constants live in `weights.json`, fitted on the 12 public
practice snapshots; leave-one-snapshot-out validation (mean score 0.69
over the 12, 0.58 over the nine breakout weeks, empty on all three
no-breakout weeks) chose the regularization and blend. The list length
maximises the expected rank-weighted score, using the summed
probabilities and a breakout-count prior from the week's drift.

Before ranking, a platform-drift gate checks the whole snapshot: the
ratio of the last 7 days' total visits to the previous 7, and the median
same ratio over established games (25,000+ visits). In a week where
nothing breaks out the platform drifts down and both measures sit well
below their breakout-week values; when both are low the program returns
an empty list, which is the only answer that scores on such a week. The
gate only applies to full-size snapshots.

## Files

- `main.py` — the program (entrypoint at the repository root).
- `weights.json` — fitted logistic-regression weights and policy constants.

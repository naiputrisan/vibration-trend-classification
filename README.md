# Vibration Trend Classification

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/naiputrisan/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/naiputrisan/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty ($20 in USDC).

## What it does

`main.py` (Python 3.13, standard library only) reads every `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) — each holding a JSON array of
`[time_days, value]` vibration readings — and writes one JSON line per case
to `MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "step_stable", "onset_time": 74.088}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. The output is deterministic: the grader runs the
program twice per case and the outputs are byte-identical.

## Method

- **Floor split** — inactive/floor readings sit at a level several times
  below the operating level; the series is split at the widest
  multiplicative gap so only active readings drive the decision (isolated
  high glitches are guarded against so they cannot fake a split).
- **Evidence rules first** — fewer than 15 active readings, an active span
  under 14 days, or an end-only upward departure inside the final week are
  `insufficient_data`, per the brief.
- **Segmented change-point scan** — on log values, winsorized around a
  robust local level, every feasible split is scored under a flat/flat
  (step) model and a flat/ramp (hinge) model; a change must clear both an
  SSE-improvement bar and an absolute departure bar scaled by a MAD noise
  estimate. Rise vs. step is decided by relative fit plus a post-segment
  halves test.
- **Spikes** — a separate scan over a tighter local level looks for a
  bounded elevated segment that recovers toward the baseline; a decaying
  segment right after a long silence is treated as a restart transient,
  not a spike.
- **Onset** — the bracket midpoint at the chosen split; for rises with a
  contaminated pre-split level (a shoulder or high regime) a
  never-falls-back level crossing is used instead, and when the fitted
  ramp overshoots a still-flat series (two-stage or saturating rise) the
  onset is corrected to just after the last reading that sits clearly
  below the ramp.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Practice set (the kit's 8 public examples, scored with the kit's own
scorer): **8/8 cases, score 100/100**.

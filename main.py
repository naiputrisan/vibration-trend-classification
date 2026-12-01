"""Vibration Trend Classification and Onset Estimation.

Reads one case ({"timestamps": [...], "values": [...]}) from each .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.  Python 3 standard library only, fully
deterministic.

Method, following the brief:
  1. Split off low inactive ("floor") readings: in sorted space the floor
     cluster sits far below the operating cluster (its median is at most
     30% of the operating median), separated by a multiplicative gap.  The
     remaining readings are the active ones.
  2. insufficient_data rules A (fewer than 15 active readings) and B (active
     span under 14 days) take precedence over shape.
  3. A change point is located by segmented regression on the winsorized
     log values: a flat baseline followed by a flat plateau (step) or by a
     rising line (sustained rise).  The split must satisfy the brief's
     confirmation counts (at least 6 active readings strictly before onset
     spanning 10 days, at least 7 at or after onset spanning 14 days) and
     the fitted departure must clear a noise-scaled existence threshold.
  4. An elevation that returns to the baseline is spike_recovery.
  5. A departure confined to the very end that cannot be confirmed falls
     under rule C (insufficient_data) when it has at least 2 elevated
     readings; a lone elevated reading is a glitch and is ignored.
  Onset is reported as the midpoint between the last baseline active
  reading and the first departed active reading.
"""

import heapq
import json
import math
import os
from statistics import median


def _prefix_medians(svals):
    """medians[k] = median of svals[:k] for every k, in O(n log n)."""
    n = len(svals)
    out = [0.0] * (n + 1)
    lo = []   # max-heap (negated) holding the lower half
    hi = []   # min-heap holding the upper half
    for k in range(n):
        x = svals[k]
        if lo and x > -lo[0]:
            heapq.heappush(hi, x)
        else:
            heapq.heappush(lo, -x)
        if len(lo) > len(hi) + 1:
            heapq.heappush(hi, -heapq.heappop(lo))
        elif len(hi) > len(lo):
            heapq.heappush(lo, -heapq.heappop(hi))
        if len(lo) > len(hi):
            out[k + 1] = -lo[0]
        else:
            out[k + 1] = 0.5 * (-lo[0] + hi[0])
    return out


def floor_split(values):
    """Boolean mask marking the operating (non-floor) readings.

    Scans the sorted values for the widest multiplicative gap (at least
    1.5x) whose lower side is centred at most 30% as high as the upper
    side.  Returns all-True when no such gap exists.
    """
    n = len(values)
    mask = [True] * n
    if n < 4:
        return mask
    order = sorted(range(n), key=lambda i: values[i])
    svals = [values[i] for i in order]
    pre_med = _prefix_medians(svals)
    suf_med = _prefix_medians(svals[::-1])[::-1]  # suf_med[k] = median of svals[k:]
    best_k = -1
    best_ratio = 1.5
    for k in range(1, n):
        lo_v = svals[k - 1]
        hi_v = svals[k]
        if lo_v <= 0 or hi_v / lo_v < best_ratio:
            continue
        upper_count = n - k
        if upper_count < 4:
            continue  # a handful of high readings is a glitch group
        if pre_med[k] <= 0.30 * suf_med[k] and (
                upper_count >= 15 or svals[-1] / hi_v >= 1.15 or k <= 2):
            best_ratio = hi_v / lo_v
            best_k = k
    if best_k > 0:
        for pos in range(best_k):
            mask[order[pos]] = False
    return mask


def local_levels(la, half):
    """Median of the log values in a window of +-half readings around each."""
    n = len(la)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(la[lo:hi]))
    return out


def robust_sigma(resid):
    """Robust standard-deviation estimate from residuals (MAD based)."""
    if not resid:
        return 0.05
    med = median(resid)
    mad = median([abs(r - med) for r in resid])
    sigma = 1.4826 * mad
    if sigma < 0.01:
        sigma = 0.01
    return sigma


class SegScan:
    """Prefix sums over (t, y) for O(1) segment SSE queries."""

    def __init__(self, ts, ys):
        n = len(ys)
        self.n = n
        self.P = [0.0] * (n + 1)
        self.Q = [0.0] * (n + 1)
        self.T = [0.0] * (n + 1)
        self.TT = [0.0] * (n + 1)
        self.TY = [0.0] * (n + 1)
        for i in range(n):
            y = ys[i]
            t = ts[i]
            self.P[i + 1] = self.P[i] + y
            self.Q[i + 1] = self.Q[i] + y * y
            self.T[i + 1] = self.T[i] + t
            self.TT[i + 1] = self.TT[i] + t * t
            self.TY[i + 1] = self.TY[i] + t * y

    def sse_flat(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = self.P[b] - self.P[a]
        return (self.Q[b] - self.Q[a]) - s * s / m

    def sse_lin(self, a, b):
        """(SSE, (alpha, beta)) for a least-squares line y ~ alpha + beta t."""
        m = b - a
        if m < 3:
            return self.sse_flat(a, b), None
        st = self.T[b] - self.T[a]
        stt = self.TT[b] - self.TT[a]
        sty = self.TY[b] - self.TY[a]
        sy = self.P[b] - self.P[a]
        syy = self.Q[b] - self.Q[a]
        det = m * stt - st * st
        if det <= 1e-12:
            return self.sse_flat(a, b), None
        beta = (m * sty - st * sy) / det
        alpha = (sy - beta * st) / m
        sse = syy - alpha * sy - beta * sty
        return (sse if sse > 0.0 else 0.0), (alpha, beta)

    def sse_hinge(self, i, mu_pre):
        """SSE of a ramp on [i, n) anchored at (t[i], mu_pre): the model is
        y = mu_pre + beta * (t - t[i]) with the least-squares beta >= 0.
        Returns (sse, beta, end_level)."""
        a, b = i, self.n
        m = b - a
        if m < 2:
            return self.sse_flat(a, b), 0.0, mu_pre
        tau = self.T[a + 1] - self.T[a]  # t[i]
        st = self.T[b] - self.T[a]
        stt = self.TT[b] - self.TT[a]
        sty = self.TY[b] - self.TY[a]
        sy = self.P[b] - self.P[a]
        syy = self.Q[b] - self.Q[a]
        suu = stt - 2.0 * tau * st + tau * tau * m
        suy = (sty - tau * sy) - mu_pre * (st - tau * m)
        syy_c = syy - 2.0 * mu_pre * sy + mu_pre * mu_pre * m
        if suu <= 1e-12:
            return syy_c, 0.0, mu_pre
        beta = suy / suu
        if beta < 0.0:
            beta = 0.0
        sse = syy_c - beta * suy
        end_level = mu_pre + beta * ((self.T[b] - self.T[b - 1]) - tau)
        return (sse if sse > 0.0 else 0.0), beta, end_level


def classify(ts, vs):
    """Return (label, onset_time or None) for one series."""
    mask = floor_split(vs)
    ta = [t for t, keep in zip(ts, mask) if keep]
    va = [v for v, keep in zip(vs, mask) if keep]

    # Rules A and B take precedence regardless of shape.
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    n = len(ta)
    la = [math.log(v) for v in va]
    lev = local_levels(la, 4)
    lev3 = local_levels(la, 1)
    sigma = robust_sigma([la[i] - lev[i] for i in range(n)])

    # Baseline level: the opening stretch (at least 10 days or 15% of span).
    span = ta[-1] - ta[0]
    base_horizon = ta[0] + max(10.0, 0.15 * span)
    base_vals = [la[i] for i in range(n) if ta[i] <= base_horizon]
    if len(base_vals) < 6:
        base_vals = la[: min(n, 8)]
    base = median(base_vals)

    d_on = max(0.07, 2.5 * sigma)        # departure threshold (log units)
    d_spike = max(0.20, 3.2 * sigma)     # spike elevation threshold
    d_exist = max(0.13, 4.5 * sigma)     # confirmed-departure size

    def pre_ok(i):
        return i >= 6 and ta[i - 1] - ta[0] >= 10.0

    def post_ok(i):
        return (n - i) >= 7 and ta[-1] - ta[i] >= 14.0

    # Winsorize the log values against the smoothed level so isolated
    # glitches cannot dominate the least-squares change-point scan.
    yw = []
    for i in range(n):
        r = la[i] - lev[i]
        cap = 3.0 * sigma
        if r > cap:
            r = cap
        elif r < -cap:
            r = -cap
        yw.append(lev[i] + r)

    # --- segmented change point: step (flat/flat) or rise (flat/linear) --
    scan = SegScan(ta, yw)
    sse_all = scan.sse_flat(0, n)
    best_step = None   # (sse, i)
    best_rise = None   # (sse, i, beta, end_level)
    for i in range(1, n):
        if not (pre_ok(i) and post_ok(i)):
            continue
        pre_sse = scan.sse_flat(0, i)
        s_step = pre_sse + scan.sse_flat(i, n)
        if best_step is None or s_step < best_step[0]:
            best_step = (s_step, i)
        mu_pre = scan.P[i] / i
        s_rise, beta, end_level = scan.sse_hinge(i, mu_pre)
        s_rise += pre_sse
        if best_rise is None or s_rise < best_rise[0]:
            best_rise = (s_rise, i, beta, end_level)

    def improvement(sse):
        if sse_all <= 1e-12:
            return 0.0
        return (sse_all - sse) / sse_all

    step_ok = False
    rise_ok = False
    if best_step is not None and improvement(best_step[0]) >= 0.18:
        i = best_step[1]
        if median(lev[i:]) - base >= d_exist:
            step_ok = True
    if best_rise is not None and improvement(best_rise[0]) >= 0.18:
        _, i, beta, end_level = best_rise
        if beta > 0 and end_level - base >= d_exist:
            rise_ok = True

    if step_ok or rise_ok:
        choose_rise = False
        if rise_ok and not step_ok:
            choose_rise = True
        elif rise_ok and step_ok:
            if best_rise[0] < 0.95 * best_step[0]:
                choose_rise = True
            else:
                i = best_step[1]
                post = lev[i:]
                half = len(post) // 2
                if half:
                    halves = median(post[half:]) - median(post[:half])
                    if (halves > max(0.18, 4.0 * sigma)
                            and best_rise[0] < 1.15 * best_step[0]):
                        choose_rise = True
        if choose_rise:
            # Onset of a rise.  When the level just before the hinge split
            # already sits above the opening baseline (a shoulder or a high
            # operating regime, as in dev-1), the split smears early: use
            # the first smoothed-level crossing of a clear departure
            # threshold after which the level never falls back to the
            # baseline band.  Otherwise the hinge split is the onset,
            # unless the fitted ramp overshoots the still-flat observed
            # level after the split (handled below).
            hi = best_rise[1]
            pre_lev = median(lev[max(0, hi - 5):hi]) if hi >= 3 else base
            if pre_lev - base >= 0.8 * d_on:
                d_rise_on = max(0.26, 4.0 * sigma)
                suf_min = [0.0] * (n + 1)
                suf_min[n] = float("inf")
                for cand in range(n - 1, -1, -1):
                    suf_min[cand] = lev[cand] if lev[cand] < suf_min[cand + 1] \
                        else suf_min[cand + 1]
                j = -1
                for cand in range(1, n):
                    if lev[cand] >= base + d_rise_on:
                        if suf_min[cand] >= base + 0.5 * d_on:
                            j = cand
                            break
                if j < 0:
                    j = hi
                return "sustained_rise", 0.5 * (ta[j - 1] + ta[j])
            mu_pre = scan.P[hi] / hi
            beta = best_rise[2]
            # If the fitted ramp systematically overshoots the still-flat
            # observed level right after the split, the split smeared
            # early (two-stage or saturating rise): the onset is just
            # after the last reading that still sits clearly below the
            # ramp.  Otherwise the split itself is the onset.
            w = max(3, min(10, n - hi))
            overshoot = sum(mu_pre + beta * (ta[m] - ta[hi]) - lev[m]
                            for m in range(hi, hi + w)) / w
            if overshoot <= max(0.04, 0.6 * sigma):
                return "sustained_rise", 0.5 * (ta[hi - 1] + ta[hi])
            below_tol = max(0.03, 0.5 * sigma)
            run_end = -1
            gap = 0
            for cand in range(hi, min(n, hi + 40)):
                if lev[cand] < mu_pre + beta * (ta[cand] - ta[hi]) - below_tol:
                    run_end = cand
                    gap = 0
                elif run_end >= 0:
                    gap += 1
                    if gap > 2:
                        break
            j = run_end + 1 if run_end >= hi + 2 else hi
            if j <= 0 or j >= n:
                j = hi
            return "sustained_rise", 0.5 * (ta[j - 1] + ta[j])
        i = best_step[1]
        return "step_stable", 0.5 * (ta[i - 1] + ta[i])

    # --- spike: an elevation that recovers --------------------------------
    j = 0
    while j < n:
        if lev3[j] >= base + d_spike:
            k = j
            while k + 1 < n and lev3[k + 1] >= base + d_spike:
                k += 1
            seg_count = k - j + 1
            seg_span = ta[k] - ta[j]
            after = lev[k + 1:]
            recovered = False
            if len(after) >= 3:
                rec_med = median(after[: max(3, len(after) // 2)])
                peak = max(lev3[j:k + 1])
                if rec_med <= base + max(0.22, 0.45 * (peak - base)):
                    recovered = True
            gap_before = ta[j] - ta[j - 1] if j > 0 else 0.0
            transient = gap_before >= 5.0 and seg_span < 3.0
            if (seg_count >= 2 and seg_span >= 1.0 and recovered
                    and not transient and pre_ok(j) and post_ok(j)):
                s = j
                while s > 0 and la[s - 1] >= base + d_on:
                    s -= 1
                onset = 0.5 * (ta[s - 1] + ta[s]) if s > 0 else ta[0]
                return "spike_recovery", onset
            j = k + 1
        else:
            j += 1

    # --- unconfirmable departures -----------------------------------------
    # Rule C proper: a short elevated suffix (2..5 readings) ending close
    # to the series end.  A longer elevated suffix only counts as an
    # unconfirmable departure when it is compressed into the last 14 days
    # or is a genuinely large departure that failed confirmation; a long
    # gentle suffix is negligible drift (no_change).
    tail_start = n
    for i in range(n - 1, -1, -1):
        if lev3[i] >= base + d_on:
            tail_start = i
        else:
            break
    if tail_start < n:
        elevated = sum(1 for i in range(tail_start, n)
                       if la[i] >= base + d_on)
        if elevated >= 2:
            if elevated <= 5 and tail_start > 0:
                mid = 0.5 * (ta[tail_start - 1] + ta[tail_start])
                if ta[-1] - mid < 7.0:
                    return "insufficient_data", None
            end_level = median(lev[tail_start:])
            if (ta[-1] - ta[tail_start] < 14.0
                    or end_level - base >= d_exist):
                return "insufficient_data", None
    if max(lev) - base >= d_exist:
        return "insufficient_data", None

    return "no_change", None


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    answer = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            solve_file(os.path.join(in_dir, name),
                       os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()

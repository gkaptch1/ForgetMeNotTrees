#!/usr/bin/env python3
"""Proof size against age for the tradeoff grid's measured cells, grouped
by what the auditor has to hold.

Proof size over what the non-membership proofs cover, error bars over the
probes at each point, a right-hand verification-time axis fitted linearly
from the raw points, and dashed verticals at monthly intervals — drawn from
the measured cells under `rust/results/grid_bucketed/` (10,500 entries per
epoch) or `rust/results/grid_bucketed/rate23000/` (23,000), one `virtual_bench` run
per (window, m) cell, bucketed labels (`latest_bucketed` /
`monitor_bucketed`: one label per identity and bucket).

One figure per proof type per auditor-storage group — a lookup and a monitor
are different actions and are never overlaid — with every cell of the group
on it, colour = window. Two groupings:

  --group-by m       (default) one figure per filter size m. The auditor's
                     memory is what picks m — its running filter is 2^m/8
                     bytes dense, and the packed roots it retains scale with
                     that at a given load — so a figure is "what a reader
                     pays at this auditor size, by window".
  --group-by state   one figure per power-of-two tier of the auditor's
                     modeled retained state (the tradeoff_grid CSV's
                     state_max_bytes when present, else the same EF model
                     here, ~10% under it), nearest tier in log space.

The x axis is ENTRIES covered, at the cells' rate (the CSV's
`entries_per_epoch`) per 30-second epoch, so the month lines are 86,400 ×
rate entries apart (907M at the Feb-2026 rate of 10,500). One run draws one
rate directory: the script refuses cells that disagree on the rate, and a
predictor CSV at another rate. Every cell is drawn at its own larger size
(2^34 entries = 568 days at 10,500; 2^35 = 519 days at 23,000, or 2^34 for
the two cells that stop there) unless `--size` picks one. Every size includes
the ECVRF proofs; the verification axis is the cell machine's (its ECVRF is
~2.7x the laptop's).

`--privacy-window 11.4` draws ONE figure instead: the label rotation held at
the longest cell's window for every configuration, one line per window at a
single filter false-positive rate (`--privacy-fp`, 7.5%: the Feb-2026 cells'
diagonal, m = 29 / 30 / 31; the 23,000 cells' diagonal is 8.8%) keyed by the
auditor RAM it needs (116 / 232 / 464 MB at the Feb-2026 rate — doubling
with the window), so
the spread between the lines is what the auditor's state buys and nothing
else. Projected from the measured proofs: the ECVRF part is additive and
fixed per label (80 bytes, and the per-label verify time each row measured)
and a label's openings are one per filter bucket whatever the rotation, so
each proof is re-labelled for the fixed rotation exactly, up to one mask bit
per extra bucket a label is live over. The right-hand axis is approximate:
one line through the origin fitted to verification time against proof size
over every configuration's projected proofs (under a fixed rotation the time
depends mostly on age, so it is accurate to about a factor of two); the
script prints the measured number for the text. The monitor's
figure is the single-column form — 5 x 4 inches, log x, cut at
`--monitor-max-months` (3) — since its ladder spans an hour to a year.

Usage:
  python python/generate_grid_results.py                   # figures/grid_{lookup,monitor}_m{29,30,31,32}.pdf
  python python/generate_grid_results.py --group-by state  # figures/grid_{lookup,monitor}_state{128,256,512}MB.pdf
  python python/generate_grid_results.py --privacy-window 11.4 --types lookup   # figures/grid_lookup_privacy11.4d.pdf
  python python/generate_grid_results.py --types lookup --format png
"""

import argparse
import glob
import math
import os
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

matplotlib.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'legend.fontsize': 8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_DIR, 'rust', 'results', 'grid_bucketed')
DEFAULT_PREDICTOR = os.path.join(REPO_DIR, 'rust', 'target', 'grid', 'tradeoff_grid.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')

# The rate is NOT a constant here: every function that needs it takes the
# one `rate` main derives from the cells' `entries_per_epoch` column
# (10,500 for the Feb-2026 cells; see rust/docs/whatsapp_update_rate.md §5).
K = 2
EPOCHS_PER_DAY = 86400 / 30


def entries_per_month(rate):
    return EPOCHS_PER_DAY * rate * 30  # 30-day month


def preset_for(rate):
    """The `tradeoff_grid --preset` that writes a predictor at `rate`."""
    return 'feb2026' if rate == 10_500 else f'rate{rate}'

PROOF_TYPES = {
    'lookup': ('latest_bucketed', '-'),
    'monitor': ('monitor_bucketed', '--'),
    'latest': ('latest', ':'),
}

# ColorBrewer Dark2, as the other figures use: one colour per window. The
# two windows only the 2026 rate directories have are ColorBrewer RdBu's
# poles: Dark2's own next slots (#e7298a, #66a61e) fail the dataviz
# validator beside these three (#e7298a↔#1b9e77 is ΔE 1.7 for a deutan,
# #66a61e under 3:1 contrast); with these every pair of each directory's
# four clears ΔE 11.6 (`validate_palette.js --pairs all`, light mode).
WINDOW_COLORS = {'0p7d': '#2166ac', '1p4d': '#b2182b', '2p8d': '#1b9e77',
                 '5p7d': '#d95f02', '11p4d': '#7570b3'}
M_COLORS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']


def cell_of(path):
    m = re.search(r'grid_(\d+p\d+d)_m(\d+)\.csv$', os.path.basename(path))
    return (m.group(1), int(m.group(2))) if m else None


def window_days(window):
    return float(window.replace('p', '.').rstrip('d'))


def window_leaves(window):
    # The windows are powers of two of epochs; the name carries rounded days.
    return 1 << round(math.log2(window_days(window) * EPOCHS_PER_DAY))


def window_label(window):
    return f'{window_days(window):g} d'


# ---- the auditor's retained state, for titles and the state grouping ----

def packed_bits(n_set, m):
    """Elias–Fano size of a filter with `n_set` of 2^m bits set."""
    if n_set <= 0:
        return 0.0
    return n_set * (2 + math.floor(math.log2((1 << m) / n_set)))


def bucket_fp(window, m, rate):
    """A bucket root's false-positive rate at close: load^k."""
    n = window_leaves(window) * rate
    load = 1.0 - math.exp(-K * n / float(1 << m))
    return load ** K


def state_max_bytes_model(window, m, rate):
    """One packed root of every size below the window, the moment before
    it closes — the EF model, ~10% under `packed_bloom_bytes`."""
    total = 0.0
    size = 1
    while size < window_leaves(window):
        n = size * rate
        bits = (1 << m) * (1.0 - math.exp(-K * n / float(1 << m)))
        total += packed_bits(bits, m) / 8
        size *= 2
    return total


def predictor_state(path, rate):
    if not path or not os.path.exists(path):
        return {}
    p = pd.read_csv(path)
    off = sorted({float(r) for r in p['rate'].unique() if abs(float(r) / rate - 1) > 0.01})
    if off:
        raise SystemExit(f'{path} is a predictor at rate {off}, the cells are at {rate}: '
                         f'run `tradeoff_grid --preset {preset_for(rate)} --csv <path>` '
                         f'and pass it with --predictor')
    p = p.drop_duplicates(subset=['window_epochs', 'm'])
    return {(int(r.window_epochs), int(r.m)): float(r.state_max_bytes) for r in p.itertuples()}


# ---- the figure ----

def load_raw(csv_path, size=None):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    df['proof_kb'] = df['proof_bytes'] / 1024.0
    n = df['n_leaves'].max() if size is None else size
    return df[df['n_leaves'] == n].copy()


def aggregate(df):
    stats = df.groupby('entries_since').agg(
        size_mean=('proof_kb', 'mean'),
        size_std=('proof_kb', 'std'),
        vfy_mean=('verify_ms', 'mean'),
        vfy_std=('verify_ms', 'std'),
        labels_mean=('absence_labels', 'mean'),
        n=('proof_kb', 'size'),
    ).reset_index()
    return stats.sort_values('entries_since')


def fit_size_to_time(df):
    a, b = np.polyfit(df['proof_kb'].values, df['verify_ms'].values, 1)
    return float(a), float(b)


def add_verify_time_axis(ax, fit):
    slope, intercept = fit
    secax = ax.secondary_yaxis(
        'right',
        functions=(lambda s: slope * s + intercept,
                   lambda t: (t - intercept) / slope),
    )
    secax.set_ylabel('Verification Time (ms)')


def draw_month_milestones(ax, x_max_millions, rate, max_months=None):
    """Dashed verticals at monthly intervals, as in the latest figure, at
    the cells' rate. Labels past month 13 sit at the bottom of the line to
    stay clear of the data on the dense right side."""
    per_month = entries_per_month(rate) / 1e6
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    n = int(x_max_millions // per_month) if max_months is None else max_months
    for i in range(1, n + 1):
        x_pos = i * per_month
        label = f'{i} month' + ('s' if i > 1 else '')
        ax.axvline(x_pos, linestyle='--', color='gray', alpha=0.5, linewidth=0.8)
        if i <= 13:
            ax.text(x_pos, ymin + 0.95 * (ymax - ymin), label,
                    rotation=90, va='top', ha='right', fontsize=7, color='gray')
        else:
            ax.text(x_pos, ymin + 0.05 * (ymax - ymin), label,
                    rotation=90, va='bottom', ha='right', fontsize=7, color='gray')
    if max_months is None:
        ax.set_xlim(xmin, xmax)
    else:
        ax.set_xlim(xmin, max(xmax, n * per_month * 1.01))


def generate_size_figure(series, output_path, rate, size_to_time=None, title=None):
    """`series`: [(label, stats, color, linestyle)]."""
    fig, ax_size = plt.subplots(1, 1, figsize=(14, 4))

    x_max = 0.0
    for label, stats, color, style in series:
        x = stats['entries_since'].values / 1e6
        x_max = max(x_max, x.max())
        ax_size.errorbar(x, stats['size_mean'], yerr=stats['size_std'],
                         marker='o', markersize=3, capsize=2, linewidth=1.2,
                         color=color, linestyle=style, label=label)

    ax_size.set_xlabel('Entries covered by non-membership proofs (billions)')
    ax_size.set_ylabel('Proof Size (KB)')
    ax_size.grid(True, alpha=0.3)
    # Centre left: clear of the month labels along the top and of the
    # curves, which rise to the right.
    ax_size.legend(loc='center left', ncol=max(1, len(series) // 2))
    if title:
        ax_size.set_title(title, fontsize=10)

    if size_to_time is not None:
        add_verify_time_axis(ax_size, size_to_time)

    # 568 days at 2^34 is 19 months at the Feb-2026 rate; the latest
    # figure draws to 20.
    months = int(np.ceil(x_max / (entries_per_month(rate) / 1e6)))
    draw_month_milestones(ax_size, x_max, rate, max_months=months)
    ax_size.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}'))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure written to {output_path}')


def select(df, proof_type):
    return df[df['proof_type'] == proof_type]


def mb(b):
    return f'{b / 1e6:.0f} MB'


# ---- a fixed privacy window: what doubling the auditor's state buys ----

VRF_PROOF_BYTES = 80  # vrf::PROOF_LEN


def project_privacy_window(df, privacy_leaves):
    """Re-label a cell's measured proofs for labels that rotate every
    `privacy_leaves` instead of every filter bucket.

    The ECVRF part of a proof is additive and fixed per label — 80 bytes, and
    the per-label verify time the row itself measured — and a label's
    openings are one per FILTER bucket its range crosses whatever the label
    span, so the projection is: measured bytes, minus the VRF proofs it
    carried (`vrf_count`: a lookup's own bucket plus one per later bucket, a
    monitor's one per bucket), plus the labels an 11.4-day rotation needs
    over the same range (one per span intersecting `[since, head)` — for a
    lookup `since = head − leaves_since` is its entry's position, so the
    count includes the entry's own span, matching `vrf_count`), and likewise
    for the verify time. Exact up to one mask bit per extra bucket a label is
    live over.
    """
    out = df.copy()
    head = out['n_leaves'].astype(int)
    since = (head - out['leaves_since'].astype(int)).clip(lower=1)
    labels_new = (head - 1) // privacy_leaves - (since - 1) // privacy_leaves + 1
    labels_old = out['vrf_count'].astype(float)
    per_label_ms = out['vrf_verify_ms'] / labels_old
    out['proof_bytes'] = out['proof_bytes'] - VRF_PROOF_BYTES * labels_old + VRF_PROOF_BYTES * labels_new
    out['proof_kb'] = out['proof_bytes'] / 1024.0
    out['verify_ms'] = (out['verify_ms'] - out['vrf_verify_ms']) + per_label_ms * labels_new
    out['absence_labels'] = labels_new
    return out


def generate_fixed_privacy_figure(series, output_path, rate, title=None, column=False, max_months=None,
                                  verify=None):
    """`series`: [(label, stats, color)]. `verify`: every line's projected
    rows; when given, the right-hand axis is one line through the origin
    fitted to their verification time against proof size (approximate: under
    a fixed rotation the time depends mostly on age, the same for every line).

    `column`: the single-column form — 5 x 4 inches, a log x axis so the ladder's hour, day, week and month
    points all show, milestones at a day, a week, a month and three months
    — cut at `max_months`."""
    fig, ax_size = plt.subplots(1, 1, figsize=(5, 4) if column else (14, 4))

    x_cut = max_months * entries_per_month(rate) / 1e6 if max_months else None
    # The column form starts at a day: the ladder's 1-hour point is inside
    # the open bucket for every configuration and only confuses.
    x_floor = EPOCHS_PER_DAY * rate / 1e6 if column else None
    x_max = 0.0
    for label, stats, color in series:
        if x_cut is not None:
            stats = stats[stats['entries_since'] / 1e6 <= x_cut * 1.001]
        if x_floor is not None:
            stats = stats[stats['entries_since'] / 1e6 >= x_floor * 0.999]
        x = stats['entries_since'].values / 1e6
        x_max = max(x_max, x.max())
        ax_size.errorbar(x, stats['size_mean'], yerr=stats['size_std'],
                         marker='o', markersize=3, capsize=2, linewidth=1.2,
                         color=color, label=label)
    ax_size.set_xlabel('Entries covered by non-membership proofs'
                       + (' (millions)' if column else ' (billions)'))
    ax_size.set_ylabel('Proof Size (KB)')
    ax_size.grid(True, alpha=0.3)
    # No title on either paper figure: what it is goes in the caption. The
    # script prints `title` so the caption has the configuration to hand.
    if title:
        print(f'  {title}')

    if column:
        ax_size.set_xscale('log')
        # Centre left: under the milestone labels along the top, above the
        # ~1 KB in-window points along the bottom.
        ax_size.legend(loc='center left', fontsize=7)
        per_day = EPOCHS_PER_DAY * rate / 1e6
        milestones = [('1 day', per_day), ('1 week', 7 * per_day),
                      ('1 month', 30 * per_day), ('3 months', 90 * per_day)]
        ax_size.set_ylim(bottom=0)
        ymin, ymax = ax_size.get_ylim()
        for label, x_pos in milestones:
            if x_cut is not None and x_pos > x_cut * 1.001:
                continue
            ax_size.axvline(x_pos, linestyle='--', color='gray', alpha=0.5, linewidth=0.8)
            # At the head of the line, where the curves have not risen yet
            # — except the last, which they reach: that one at the foot.
            at_foot = label == milestones[-1][0] or (x_cut is not None and x_pos >= x_cut * 0.999)
            if at_foot:
                ax_size.text(x_pos, ymin + 0.03 * (ymax - ymin), label,
                             rotation=90, va='bottom', ha='right', fontsize=7, color='gray')
            else:
                ax_size.text(x_pos, ymin + 0.97 * (ymax - ymin), label,
                             rotation=90, va='top', ha='right', fontsize=7, color='gray')
        ax_size.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    else:
        ax_size.legend(loc='center left')
        months = int(np.ceil(x_max / (entries_per_month(rate) / 1e6)))
        draw_month_milestones(ax_size, x_max, rate, max_months=months)
        ax_size.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}'))

    if verify is not None:
        v = verify
        if x_cut is not None:
            v = v[v['entries_since'] / 1e6 <= x_cut * 1.001]
        if x_floor is not None:
            v = v[v['entries_since'] / 1e6 >= x_floor * 0.999]
        # Approximate: one line through the origin fitted over every configuration.
        slope = float((v['proof_kb'] * v['verify_ms']).sum() / (v['proof_kb'] ** 2).sum())
        print(f'  verify axis: {slope:.4f} ms per KB')
        secax = ax_size.secondary_yaxis('right', functions=(lambda k: slope * k, lambda t: t / slope))
        secax.set_ylabel('Approx. Verification Time (ms)')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure written to {output_path}')


def cells_rate(cells):
    """The ONE rate every loaded cell was run at: a figure set is one rate
    directory, never a mix."""
    rates = sorted({int(r) for df in cells.values() for r in df['entries_per_epoch'].unique()})
    if len(rates) != 1:
        raise SystemExit(f'the cells disagree on entries_per_epoch: {rates} — point --results '
                         f'at ONE rate directory')
    return rates[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', default=RESULTS_DIR,
                        help='directory of grid_<window>_m<m>.csv')
    parser.add_argument('--fig-dir', default=FIG_DIR, help='directory to write the figures into')
    parser.add_argument('--group-by', choices=['m', 'state'], default='m')
    parser.add_argument('--types', default='lookup,monitor',
                        help='comma-separated subset of lookup,monitor,latest to overlay')
    parser.add_argument('--size', type=int, default=None,
                        help="n_leaves of the size to plot (default: each cell's larger size)")
    parser.add_argument('--predictor', default=DEFAULT_PREDICTOR,
                        help='tradeoff_grid CSV for the auditor state in titles and the state tiers')
    parser.add_argument('--format', default='pdf', help='pdf or png')
    parser.add_argument('--privacy-window', type=float, default=None, metavar='DAYS',
                        help='ONE figure instead: hold the label rotation at this many days for '
                             'every window (11.4 = the longest cell) and show what the auditor '
                             "state buys — one line per window at --privacy-m, legend keyed by "
                             'auditor RAM. Projected from the measured openings and ECVRF counts.')
    parser.add_argument('--privacy-fp', type=float, default=0.075,
                        help="the filter false-positive rate at bucket close every line of the "
                             "--privacy-window figure uses (each window takes its nearest m; "
                             "7.5%% is the Feb-2026 cells' diagonal, m = 29 / 30 / 31; the 23,000 "
                             "cells' diagonal is 8.8%%)")
    parser.add_argument('--monitor-max-months', type=float, default=3,
                        help='the --privacy-window monitor figure is single-column, log x, cut here')
    parser.add_argument('--privacy-m', type=int, default=None,
                        help='instead: one m for every line (a window without it falls back '
                             'to its lowest m)')
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.results, 'grid_*d_m*.csv')))
    if not paths:
        raise SystemExit(f'no grid_*d_m*.csv under {args.results}')
    cells = {cell_of(p): load_raw(p, args.size) for p in paths}
    kinds = [k.strip() for k in args.types.split(',')]
    rate = cells_rate(cells)
    per_month = entries_per_month(rate)

    exact = predictor_state(args.predictor, rate)
    def state_of(window, m):
        return exact.get((window_leaves(window), m)) or state_max_bytes_model(window, m, rate)

    # Group the cells.
    groups = {}
    for (window, m) in cells:
        if args.group_by == 'm':
            key = m
        else:
            # Nearest power-of-two tier in log space, in MB.
            key = 1 << round(math.log2(state_of(window, m) / 1e6))
        groups.setdefault(key, []).append((window, m))

    if args.privacy_window is not None:
        privacy_leaves = 1 << round(math.log2(args.privacy_window * EPOCHS_PER_DAY))
        privacy_days = round(privacy_leaves / EPOCHS_PER_DAY, 1)
        # One filter false-positive rate for every line — the cells' diagonal
        # (m rises one step per doubling of the window), where the auditor's
        # state doubles exactly: 116 / 232 / 464 MB at 7.5% FP (Feb-2026). Each window
        # takes the m whose FP at bucket close is nearest the target; a
        # fixed m instead with --privacy-m.
        picks = {}
        if args.privacy_m is not None:
            for (window, m) in cells:
                if m == args.privacy_m:
                    picks[window] = m
                elif picks.get(window, 99) != args.privacy_m and m < picks.get(window, 99):
                    picks[window] = m
        else:
            for (window, m) in cells:
                fp = bucket_fp(window, m, rate)
                if window not in picks or abs(math.log(fp / args.privacy_fp)) < abs(
                        math.log(bucket_fp(window, picks[window], rate) / args.privacy_fp)):
                    picks[window] = m
        members = sorted(picks.items(), key=lambda c: window_days(c[0]))
        one_m = len({m for _, m in members}) == 1
        fps = [bucket_fp(w, m, rate) for w, m in members]
        one_fp = max(fps) / min(fps) < 1.05
        for kind in kinds:
            proof_type, _ = PROOF_TYPES[kind]
            series = []
            projected = []
            for window, m in members:
                sub = select(cells[(window, m)], proof_type)
                if sub.empty:
                    continue
                proj = project_privacy_window(sub, privacy_leaves)
                state = state_of(window, m)
                legend = (rf'auditor {mb(state)}: {window_label(window)} filter buckets'
                          + ('' if one_m else rf', $m = 2^{{{m}}}$'))
                if kind == 'monitor':  # the single-column figure's legend
                    legend = (rf'auditor {mb(state)} ({window_label(window)}'
                              + ('' if one_m else rf', $m = 2^{{{m}}}$') + ')')
                series.append((legend, aggregate(proj), WINDOW_COLORS.get(window)))
                projected.append(proj)
            if not series:
                continue
            # Verification is nearly the same for every line (one ECVRF per
            # rotation span covered): the text quotes this number, and the
            # figure's right axis is a fit over all the lines.
            verify_stats = aggregate(pd.concat(projected, ignore_index=True))
            oldest = verify_stats.iloc[-1]
            year = verify_stats.iloc[(verify_stats['entries_since'] - 12 * per_month).abs().argmin()]
            print(f'{proof_type}: verification {year["vfy_mean"]:.1f} ms at {year["entries_since"] / per_month:.0f} months '
                  f'({year["labels_mean"]:.0f} labels), {oldest["vfy_mean"]:.1f} ms at '
                  f'{oldest["entries_since"] / per_month:.0f} months ({oldest["labels_mean"]:.0f} labels), '
                  f'any configuration, on the cell machine')
            what = f'{proof_type}'
            generate_fixed_privacy_figure(
                series,
                os.path.join(args.fig_dir, f'grid_{kind}_privacy{privacy_days:g}d.{args.format}'),
                rate,
                column=(kind == 'monitor'),
                max_months=(args.monitor_max_months if kind == 'monitor' else None),
                verify=pd.concat(projected, ignore_index=True),
                title=f'{what} — privacy window {privacy_days:g} d'
                      + (rf' and $m = 2^{{{members[0][1]}}}$' if one_m
                         else f' and {100 * fps[0]:.1f}% filter FP' if one_fp else '')
                      + ' for every configuration (projected from the measured openings)',
            )
        raise SystemExit(0)

    # A lookup and a monitor are different actions, so each proof type gets
    # its own figure per group; within a figure the group's cells overlay.
    for kind in kinds:
        proof_type, _ = PROOF_TYPES[kind]
        for key in sorted(groups):
            members = sorted(groups[key], key=lambda c: (window_days(c[0]), c[1]))
            series = []
            raw = []
            for i, (window, m) in enumerate(members):
                # By m, the window is what varies; by state tier it is
                # mostly m within one window, so colour follows the member.
                color = (WINDOW_COLORS.get(window) if args.group_by == 'm'
                         else M_COLORS[i % len(M_COLORS)])
                sub = select(cells[(window, m)], proof_type)
                if sub.empty:
                    continue
                name = (window_label(window) if args.group_by == 'm'
                        else rf'{window_label(window)}, $m = 2^{{{m}}}$')
                series.append((name, aggregate(sub), color, '-'))
                raw.append(sub)
            if not series:
                continue
            fit = fit_size_to_time(pd.concat(raw, ignore_index=True))
            states = [state_of(w, m) for w, m in members]
            what = f'{proof_type}'
            if args.group_by == 'm':
                title = (rf'{what} — $m = 2^{{{key}}}$: auditor running filter {mb((1 << key) / 8)}, '
                         f'retained state {mb(min(states))}–{mb(max(states))} by window')
                out = f'grid_{kind}_m{key}.{args.format}'
            else:
                title = f'{what} — auditor state ≈ {key} MB ({mb(min(states))}–{mb(max(states))})'
                out = f'grid_{kind}_state{key}MB.{args.format}'
            generate_size_figure(series, os.path.join(args.fig_dir, out), rate, size_to_time=fit, title=title)

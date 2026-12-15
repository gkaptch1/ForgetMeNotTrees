#!/usr/bin/env python3
"""Scatter plot of WhatsApp KT proof sizes against ours, per epoch of a trace.

Reads ``kt_compare_<trace>_m<M>_verify.csv`` for every m given (one
``kt_compare`` run per m; see the README). The default, m = 30, draws the
paper's Fig. 4 (its two subfigures, one per trace): one "Ours" series
beside the WhatsApp series, with each series' min-max range marked to the
right of the points. Given several m, it draws one "Ours" series per m
instead; the filter size enters the bundle only through the Elias-Fano
positions (about one more bit per set position per doubling of the
filter), so the series are parallel and close, and the legend carries
each m's mean proof size and mean advantage.
"""

import argparse
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import os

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
RESULTS_DIR = os.path.join(REPO_DIR, 'rust', 'results')
FIG_DIR = os.path.join(REPO_DIR, 'figures')

TRACES = [('oct', 'kt_comparison_oct_by_m.pdf'), ('feb', 'kt_comparison_feb_by_m.pdf')]
COLORS = ['#1b9e77', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d']
DEFAULT_MS = '30'  # the paper's Fig. 4; the committed CSVs also cover 27,29,31,32
WHATSAPP_COLOR = '#d95f02'


def draw_range_bars(ax, df, series_colors):
    """Mark each series' min and max to the right of the points (Fig. 4)."""
    x_max = df['epoch'].max()
    bar_x = x_max * 1.06
    tick = x_max * 0.008
    for series, color in series_colors:
        lo, hi = df[series].min(), df[series].max()
        ax.plot([bar_x, bar_x], [lo, hi], color=color, lw=1.8, zorder=4)
        for y in (lo, hi):
            ax.plot([bar_x - tick, bar_x + tick], [y, y], color=color, lw=1.8, zorder=4)
            ax.text(bar_x + x_max * 0.016, y, f'{y:.0f}', color=color, fontsize=8, va='center')
    ax.set_xlim(right=x_max * 1.17)


def plot_by_m(results_dir, trace, ms, out_path):
    frames = {}
    for m in ms:
        path = os.path.join(results_dir, f'kt_compare_{trace}_m{m}_verify.csv')
        if not os.path.exists(path):
            print(f'  (no {os.path.basename(path)}; skipping m={m})')
            continue
        df = pd.read_csv(path).rename(columns={
            'whatsapp_proof_kb': 'whatsapp_kb',
            'our_proof_kb': 'ours_kb',
        })
        # Normalize epochs to start at 0.
        df['epoch'] = df['epoch'] - df['epoch'].min()
        frames[m] = df
    if not frames:
        raise SystemExit(f'no per-m CSVs for trace {trace} under {results_dir}')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))

    first = next(iter(frames.values()))
    ax.scatter(first['epoch'], first['whatsapp_kb'], s=3, alpha=0.5,
               color=WHATSAPP_COLOR, label='WhatsApp KT', zorder=2)

    if len(frames) == 1:
        # The paper's Fig. 4: the caption names m and the ranges are drawn.
        ax.scatter(first['epoch'], first['ours_kb'], s=3, alpha=0.5,
                   color=COLORS[0], label='Ours', zorder=3)
        draw_range_bars(ax, first, [('whatsapp_kb', WHATSAPP_COLOR),
                                    ('ours_kb', COLORS[0])])
    else:
        caps = {int(df['entries_per_leaf'].iloc[0]) for df in frames.values()
                if 'entries_per_leaf' in df.columns}
        for color, (m, df) in zip(COLORS, sorted(frames.items())):
            # The ratio is the claim this figure exists to support, so state
            # it rather than leaving it to be eyeballed off a log axis.
            ratio = (df['whatsapp_kb'] / df['ours_kb']).mean()
            ax.scatter(df['epoch'], df['ours_kb'], s=3, alpha=0.5, color=color,
                       label=f'Ours, $m = 2^{{{m}}}$ ({df["ours_kb"].mean():.1f} KB mean, {ratio:.0f}x)',
                       zorder=3)
        # The leaf cap dominates this figure: an epoch's payload is one
        # summary per LEAF, so a run at one entry per leaf pays that per KEY.
        # The CSV records the cap; say which one the runs used.
        cap_note = ''
        if caps == {0}:
            cap_note = 'one leaf per epoch'
        elif len(caps) == 1:
            cap_note = f'{caps.pop()} entries/leaf'
        ax.set_title(cap_note, fontsize=9, color='#555555')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Proof Size (KB)')
    ax.set_yscale('log')
    ax.legend(markerscale=4, loc='center right')
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure written to {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default=RESULTS_DIR,
                        help='Directory holding the kt_compare CSVs')
    parser.add_argument('--fig-dir', default=FIG_DIR,
                        help='Directory to write the PDFs into')
    parser.add_argument('--m', '--by-m', dest='ms', default=DEFAULT_MS, metavar='M,M,...',
                        help='Filter exponents to draw, one "Ours" series each, read from '
                             f'kt_compare_<trace>_m<M>_verify.csv (default {DEFAULT_MS}, '
                             'the paper\'s Fig. 4; 27,29,30,31,32 compares every m)')
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    ms = [int(x) for x in args.ms.split(',') if x.strip()]
    for trace, pdf_name in TRACES:
        plot_by_m(args.results_dir, trace, ms, os.path.join(args.fig_dir, pdf_name))

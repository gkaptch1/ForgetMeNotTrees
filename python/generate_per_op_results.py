#!/usr/bin/env python3
"""Scatter per-request proving cost against the leaves a proof covers.

Reads the per-op CSV that `fmn_loadgen --ops-csv` writes (one row per
request; a committed run directory holds it gzipped, as
`serving_ops.csv.gz`, which is read as is) and produces two pairs of
figures in --fig-dir (default figures/):

  figures/lookup_per_op_size.pdf        lookups: proof size vs the
  figures/lookup_per_op_time.pdf        leaves committed after the
                                        entry, and generation time vs
                                        the same
  figures/monitoring_per_op_size.pdf    unchanged monitors: the same
  figures/monitoring_per_op_time.pdf    pair vs the leaves in the
                                        monitored window

Both x-axes are the CSV's `covered_leaves` — the number of leaves in
the epoch window the proof's absence region spans ((entry, head] for a
lookup, (since, head] for an unchanged monitor) — so the figures share
one reading: cost as a function of how much history the proof covers.

Only rows the story is about are plotted: lookups with outcome `ok`,
monitors with outcome `unchanged`. Everything else (changed monitors,
errors, sheds) is counted to stderr so a surprising mix is visible
rather than silently dropped.

By default only rows whose `run` matches `steady` are used — the steady
cells (warm caches, measured on their own --query-seed) are the quotable
measurements; cold and repeat cells are diagnostics. Pass --runs to
select different cells, or `--runs all` to plot every row.

Then only single-worker rows are kept (--workers, default 1): the paper's
unit is per-request cost on one core, and a row from a multi-worker
ladder measures contention as well — it must not enter this scatter even
if its run happens to be named `steady`. `--workers all` disables this.
"""

import argparse
import glob
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
FIG_DIR = os.path.join(REPO_DIR, 'figures')

LOOKUP_COLOR = '#1b9e77'
MONITOR_COLOR = '#d95f02'


def default_csv():
    """Newest per-op CSV (plain or gzipped) under rust/results/serving/."""
    pattern = os.path.join(REPO_DIR, 'rust', 'results', 'serving', '*', '*ops*.csv*')
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not candidates:
        sys.exit(f'no per-op CSV found under {pattern}; pass a path explicitly')
    return candidates[-1]


def load(csv_path):
    df = pd.read_csv(csv_path)
    # Empty cells are NA by construction (unknown ≠ zero); make the
    # numeric columns numeric and keep the NAs visible.
    for col in ('micros', 'bytes', 'covered_leaves', 'script_bytes'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['ms'] = df['micros'] / 1e3
    df['kb'] = df['bytes'] / 1024.0
    df['covered_k'] = df['covered_leaves'] / 1e3
    return df


def filter_runs(df, pattern):
    """Keep rows whose run name matches `pattern` (regex; 'all' keeps
    everything). Empty matches are an error, not an empty plot."""
    if pattern == 'all':
        return df
    keep = df[df['run'].str.contains(pattern, regex=True, na=False)]
    if keep.empty:
        names = ', '.join(sorted(df['run'].unique()))
        sys.exit(f'--runs {pattern!r} matches no rows; runs in this CSV: {names}')
    for name, count in keep['run'].value_counts().items():
        print(f'  run {name}: {count} rows', file=sys.stderr)
    return keep


def filter_workers(df, spec):
    """Keep rows whose `workers` is in `spec` (comma list; 'all' keeps
    everything), reporting what was dropped."""
    if spec == 'all':
        return df
    want = {int(w) for w in spec.split(',')}
    workers = pd.to_numeric(df['workers'], errors='coerce')
    keep = df[workers.isin(want)]
    dropped = df[~workers.isin(want)]
    print(f'  --workers {spec}: {len(keep)} rows kept, {len(dropped)} dropped'
          + (f' (workers {sorted(dropped["workers"].unique().tolist())})'
             if len(dropped) else ''),
          file=sys.stderr)
    if keep.empty:
        sys.exit(f'--workers {spec} leaves no rows; workers in the selected '
                 f'runs: {sorted(df["workers"].unique().tolist())}')
    return keep


def select(df, op, outcome):
    """Rows to plot, with everything else accounted for on stderr."""
    ops = df[df['op'] == op]
    if ops.empty:
        print(f'  {op}: no rows', file=sys.stderr)
        return ops
    mix = ops['outcome'].value_counts().to_dict()
    keep = ops[ops['outcome'] == outcome].copy()
    n_na = int(keep['covered_leaves'].isna().sum())
    keep = keep.dropna(subset=['covered_leaves'])
    print(f'  {op}: {len(keep)} {outcome} rows plotted '
          f'(outcomes {mix}, {n_na} without covered_leaves dropped)',
          file=sys.stderr)
    return keep


def scatter(df, ycol, ylabel, color, output_path, y_quantile):
    fig, ax = plt.subplots(figsize=(5, 4))
    # Rasterized: tens of thousands of vector points make a paper PDF
    # slow everywhere it is viewed; the axes stay vector.
    ax.scatter(df['covered_k'], df[ycol], s=3, alpha=0.15, color=color,
               edgecolors='none', rasterized=True)
    if y_quantile < 1.0:
        cap = df[ycol].quantile(y_quantile)
        clipped = int((df[ycol] > cap).sum())
        ax.set_ylim(0, cap * 1.02)
        print(f'  y-axis capped at q{y_quantile:g} = {cap:.2f} '
              f'({clipped} points above)', file=sys.stderr)
    ax.set_xlabel('Leaves covered by proof (thousands)')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure written to {output_path}')


def generate_pair(df, name, color, y_quantile, fig_dir):
    if df.empty:
        print(f'  skipping {name} figures (no rows)', file=sys.stderr)
        return
    scatter(df, 'kb', 'Proof Size (KB)', color,
            os.path.join(fig_dir, f'{name}_per_op_size.pdf'), y_quantile)
    scatter(df, 'ms', 'Proof Generation Time (ms)', color,
            os.path.join(fig_dir, f'{name}_per_op_time.pdf'), y_quantile)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Scatter per-request cost vs leaves covered')
    parser.add_argument('csv', nargs='?', default=None,
                        help='per-op CSV from fmn_loadgen --ops-csv, plain or '
                             '.gz (default: newest under rust/results/serving/)')
    parser.add_argument('--fig-dir', default=FIG_DIR,
                        help='output directory (default: figures/); give each '
                             'run its own so they do not overwrite each other')
    parser.add_argument('--runs', default='steady',
                        help='regex selecting which run cells to plot by '
                             'the CSV `run` column (default: steady — the '
                             'fresh-draw cells; use `all` for every row)')
    parser.add_argument('--workers', default='1',
                        help='keep only rows measured with these worker '
                             'counts (comma list, or `all`; default: 1 — the '
                             'paper\'s per-core unit)')
    parser.add_argument('--y-quantile', type=float, default=0.99,
                        help='cap the y-axis at this quantile of the '
                             'plotted values so tail outliers do not '
                             'flatten the bulk (default: 0.99; 1 shows '
                             'the full range)')
    args = parser.parse_args()

    csv_path = args.csv or default_csv()
    print(f'reading {csv_path}', file=sys.stderr)
    df = filter_workers(filter_runs(load(csv_path), args.runs), args.workers)

    generate_pair(select(df, 'lookup', 'ok'), 'lookup', LOOKUP_COLOR,
                  args.y_quantile, args.fig_dir)
    generate_pair(select(df, 'monitor', 'unchanged'), 'monitoring',
                  MONITOR_COLOR, args.y_quantile, args.fig_dir)

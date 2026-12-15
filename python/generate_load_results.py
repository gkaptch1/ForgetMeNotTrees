#!/usr/bin/env python3
"""Serving throughput and latency against concurrent workers.

Reads the SUMMARY CSV that `fmn_loadgen sweep --csv` writes (one row per
op per cell — not the per-op file) and draws the closed-loop worker
ladder that `serving_bench.sh` runs with LOAD=1:

  figures/serving_throughput_vs_workers.pdf
      left:  req/s per op against workers, with the dashed ideal
             rate(w=1)·w; each rung annotated with its CPU utilization
             per worker, (user + sys) / (workers · elapsed), where the
             CSV carries rusage (Linux runs)
      right: p50 and p99 latency (ms, log scale) against workers

Each request is single-threaded; the ladder measures many independent
requests in flight, so the gap between a series and its ideal line is
contention (I/O, locks, memory bandwidth), not parallelism inside a
proof.

By default only runs whose name contains `-load-` are used (the LOAD
cells, `lookup-load-w<w>-<mix>` / `mon-load-w<w>-absent`). Files written
before the `workers` column existed still work: the worker count is then
parsed from `-w<N>-` in the run name.
"""

import argparse
import glob
import os
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# Shared with generate_per_op_results.py, so the paper's figures match.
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
# Fixed order for ladders with more than one mix per op. The four together
# sit in the colour-blind 6-8 dE band, so every series also gets its own
# marker and a legend entry.
EXTRA_COLORS = ['#7570b3', '#e7298a']
MARKERS = ['o', 's', '^', 'D']
MUTED_INK = '#6b6b6b'

COLUMNS = ['run', 'op', 'count', 'rate', 'rate_per_core', 'p50_us', 'p99_us',
           'p999_us', 'shed', 'workers', 'cores', 'filter_cache_mb',
           'cpu_user_s', 'cpu_sys_s', 'elapsed_s']
RUNG = re.compile(r'-w(\d+)-(.+)$')


def default_csv():
    """Newest summary CSV under rust/results/serving/."""
    pattern = os.path.join(REPO_DIR, 'rust', 'results', 'serving', '*', 'serving.csv')
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not candidates:
        sys.exit(f'no summary CSV found under {pattern}; pass a path explicitly')
    return candidates[-1]


def load(csv_path, runs):
    df = pd.read_csv(csv_path)
    df = df[[c for c in COLUMNS if c in df.columns]].copy()
    if runs != 'all':
        df = df[df['run'].str.contains(runs, regex=True, na=False)]
        if df.empty:
            sys.exit(f'--runs {runs!r} matches no rows in {csv_path}')
    # Rows for ops the cell did not exercise are all zeros.
    df = df[(df['op'].isin(['lookup', 'monitor'])) & (df['count'] > 0)].copy()
    if df.empty:
        sys.exit('no lookup or monitor rows with requests in the selected runs')

    parsed = df['run'].str.extract(RUNG)
    df['mix'] = parsed[1]
    from_name = pd.to_numeric(parsed[0], errors='coerce')
    if 'workers' in df.columns:
        df['workers'] = pd.to_numeric(df['workers'], errors='coerce').fillna(from_name)
    else:
        df['workers'] = from_name
    missing = int(df['workers'].isna().sum())
    if missing:
        print(f'  {missing} rows with no worker count (no column, no -w<N>- in '
              f'the run name) dropped', file=sys.stderr)
        df = df.dropna(subset=['workers'])
    df['workers'] = df['workers'].astype(int)
    df['mix'] = df['mix'].fillna('?')

    for col in ('cpu_user_s', 'cpu_sys_s', 'elapsed_s'):
        df[col] = pd.to_numeric(df[col], errors='coerce') if col in df.columns else float('nan')
    df['util'] = (df['cpu_user_s'] + df['cpu_sys_s']) / (df['workers'] * df['elapsed_s'])

    # One row per (op, mix, workers). A CSV that two ladders were appended
    # to keeps the later one, and says so.
    key = ['op', 'mix', 'workers']
    dups = int(df.duplicated(key, keep='last').sum())
    if dups:
        print(f'  {dups} repeated (op, mix, workers) rows: keeping the last',
              file=sys.stderr)
        df = df.drop_duplicates(key, keep='last')
    return df.sort_values(key)


def series_styles(df):
    """Colour and marker per (op, mix), fixed by op then mix — never by
    rank, so a filter that drops a series does not repaint the rest."""
    keys = sorted(df.groupby(['op', 'mix']).groups.keys())
    one_per_op = df.groupby('op')['mix'].nunique().max() == 1
    styles = {}
    for i, (op, mix) in enumerate(keys):
        if one_per_op:
            color = LOOKUP_COLOR if op == 'lookup' else MONITOR_COLOR
        else:
            color = [LOOKUP_COLOR, MONITOR_COLOR, *EXTRA_COLORS][i] if i < 4 else 'gray'
        styles[(op, mix)] = (color, MARKERS[i % len(MARKERS)])
    if len(keys) > 4:
        print(f'  {len(keys)} series: more than the palette holds; split the '
              f'figure with --runs', file=sys.stderr)
    return styles


def draw(df, output_path):
    styles = series_styles(df)
    fig, (ax_rate, ax_lat) = plt.subplots(1, 2, figsize=(9, 3.6))
    rungs = sorted(df['workers'].unique())

    # Utilization labels go above the highest series at a rung and below
    # the others, so two series at similar rates never print into the gap
    # between them on top of each other.
    top_rate = df.groupby('workers')['rate'].max()
    for (op, mix), s in df.groupby(['op', 'mix']):
        color, marker = styles[(op, mix)]
        label = f'{op} ({mix})'
        w = s['workers'].to_numpy()
        base = s.iloc[0]
        ideal = base['rate'] / base['workers'] * w
        ax_rate.plot(w, ideal, linestyle='--', linewidth=1.0, color=color, alpha=0.6)
        ax_rate.plot(w, s['rate'], linewidth=1.5, color=color, marker=marker,
                     markersize=5, label=label)
        for _, r in s.iterrows():
            if pd.notna(r['util']):
                above = r['rate'] >= top_rate[r['workers']]
                ax_rate.annotate(f'{r["util"]:.2f}', (r['workers'], r['rate']),
                                 textcoords='offset points', xytext=(0, 7 if above else -7),
                                 ha='center', va='bottom' if above else 'top',
                                 fontsize=7, color=MUTED_INK,
                                 bbox=dict(boxstyle='round,pad=0.1', fc='white',
                                           ec='none', alpha=0.8))
            print(f'  {label} w={r["workers"]}: {r["rate"]:.1f} req/s '
                  f'({r["rate"] / (base["rate"] / base["workers"] * r["workers"]):.2f}x ideal), '
                  f'p50 {r["p50_us"] / 1e3:.2f} / p99 {r["p99_us"] / 1e3:.2f} ms'
                  + (f', util/worker {r["util"]:.2f}' if pd.notna(r['util']) else ''),
                  file=sys.stderr)

        ax_lat.plot(w, s['p99_us'] / 1e3, linewidth=1.5, color=color, marker=marker,
                    markersize=5)
        ax_lat.plot(w, s['p50_us'] / 1e3, linewidth=1.5, linestyle=':', color=color,
                    marker=marker, markersize=5, markerfacecolor='white')

    for ax in (ax_rate, ax_lat):
        ax.set_xscale('log', base=2)
        ax.set_xticks(rungs)
        ax.set_xticklabels([str(r) for r in rungs])
        ax.set_xlabel('Concurrent workers')
        ax.grid(True, alpha=0.3)
    ax_rate.set_ylim(bottom=0)
    ax_rate.set_ylabel('Throughput (req/s)')
    ideal_proxy = Line2D([], [], linestyle='--', linewidth=1.0, color=MUTED_INK,
                         label='ideal: rate(w=1) x w')
    handles, _ = ax_rate.get_legend_handles_labels()
    ax_rate.legend(handles=[*handles, ideal_proxy], loc='upper left', frameon=False)
    if df['util'].notna().any():
        ax_rate.text(0.99, 0.02, 'labels: CPU utilization per worker',
                     transform=ax_rate.transAxes, ha='right', va='bottom',
                     fontsize=7, color=MUTED_INK)

    ax_lat.set_yscale('log')
    plain = FuncFormatter(lambda v, _: f'{v:g}')
    ax_lat.yaxis.set_major_formatter(plain)
    ax_lat.yaxis.set_minor_formatter(plain)
    ax_lat.set_ylabel('Latency (ms)')
    ax_lat.legend(handles=[
        Line2D([], [], color=MUTED_INK, linewidth=1.5, marker='o', markersize=5, label='p99'),
        Line2D([], [], color=MUTED_INK, linewidth=1.5, linestyle=':', marker='o',
               markersize=5, markerfacecolor='white', label='p50'),
    ], loc='upper left', frameon=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure written to {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Serving throughput and latency vs concurrent workers')
    parser.add_argument('csv', nargs='?', default=None,
                        help='summary CSV from fmn_loadgen sweep --csv '
                             '(default: newest rust/results/serving/*/serving.csv)')
    parser.add_argument('--runs', default='-load-',
                        help='regex selecting run cells by the `run` column '
                             '(default: -load- — the LOAD ladder; `all` for every row)')
    parser.add_argument('--out', default=os.path.join(FIG_DIR, 'serving_throughput_vs_workers.pdf'),
                        help='output path (default: figures/serving_throughput_vs_workers.pdf)')
    args = parser.parse_args()

    csv_path = args.csv or default_csv()
    print(f'reading {csv_path}', file=sys.stderr)
    draw(load(csv_path, args.runs), args.out)

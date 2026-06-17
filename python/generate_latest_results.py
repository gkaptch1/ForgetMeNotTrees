#!/usr/bin/env python3
"""Generate PDF figures for latest-proof sweep results."""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import FuncFormatter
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
DEFAULT_CSV = os.path.join(REPO_DIR, 'rust', 'results', 'latest_virtual_m27.csv')
M28_CSV = os.path.join(REPO_DIR, 'rust', 'results', 'latest_virtual_m28.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')

SERIES_COLORS = {
    r'$m = 2^{27}$': '#1b9e77',
    r'$m = 2^{28}$': '#d95f02',
}


def load_raw(csv_path):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    df['proof_kb'] = df['proof_bytes'] / 1024.0
    df['verify_ms'] = df['verify_us'] / 1000.0
    return df


def aggregate(df):
    stats = df.groupby('leaves_since').agg(
        size_mean=('proof_kb', 'mean'),
        size_std=('proof_kb', 'std'),
        vfy_mean=('verify_ms', 'mean'),
        vfy_std=('verify_ms', 'std'),
    ).reset_index()
    return stats.sort_values('leaves_since')


def load_and_aggregate(csv_path):
    return aggregate(load_raw(csv_path))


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


def draw_month_milestones(ax, x_max_millions, max_months=None):
    """Add dashed vertical lines at monthly update intervals.

    Uses the monitoring-benchmark rate: 10k leaves per 30s epoch.
    Labels for months > 13 are placed at the bottom of the line to avoid
    intersecting the data in the dense right side of the plot.
    If ``max_months`` is given, draw up to that month (even past the data)
    and extend xlim to accommodate it.
    """
    leaves_per_month = (86400 / 30) * 10000 * 30  # 30-day month
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    if max_months is None:
        n = int(x_max_millions // (leaves_per_month / 1e6))
    else:
        n = max_months
    for i in range(1, n + 1):
        x_pos = i * leaves_per_month / 1e6
        label = f'{i} month' + ('s' if i > 1 else '')
        ax.axvline(x_pos, linestyle='--', color='gray', alpha=0.5, linewidth=0.8)
        if i <= 13:
            ax.text(x_pos, ymin + 0.95 * (ymax - ymin), label,
                    rotation=90, va='top', ha='right',
                    fontsize=7, color='gray')
        else:
            ax.text(x_pos, ymin + 0.05 * (ymax - ymin), label,
                    rotation=90, va='bottom', ha='right',
                    fontsize=7, color='gray')
    if max_months is None:
        ax.set_xlim(xmin, xmax)
    else:
        ax.set_xlim(xmin, max(xmax, n * leaves_per_month / 1e6 * 1.01))


def generate_size_figure(series, output_path, size_to_time=None):
    fig, ax_size = plt.subplots(1, 1, figsize=(14, 4))

    xlabel = 'Leaves covered by Bloom filter non-membership proofs (billions)'
    x_max = 0.0

    for label, stats in series:
        x = stats['leaves_since'].values / 1e6
        x_max = max(x_max, x.max())
        color = SERIES_COLORS.get(label, None)
        ax_size.errorbar(x, stats['size_mean'], yerr=stats['size_std'],
                         marker='o', markersize=3, capsize=2, linewidth=1.2,
                         color=color, label=label)

    ax_size.set_xlabel(xlabel)
    ax_size.set_ylabel('Proof Size (KB)')
    ax_size.grid(True, alpha=0.3)
    ax_size.legend()

    if size_to_time is not None:
        add_verify_time_axis(ax_size, size_to_time)

    draw_month_milestones(ax_size, x_max, max_months=20)
    ax_size.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}'))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure written to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot latest-proof sweep results')
    parser.add_argument('csv', nargs='?', default=DEFAULT_CSV,
                        help='Path to latest sweep CSV (default: rust/results/latest_virtual_m27.csv)')
    parser.add_argument('--m28-csv', default=M28_CSV,
                        help='Path to m=28 sweep CSV')
    args = parser.parse_args()

    df_m27 = load_raw(args.csv)
    series = [(r'$m = 2^{27}$', aggregate(df_m27))]
    fit_dfs = [df_m27]
    if os.path.exists(args.m28_csv):
        df_m28 = load_raw(args.m28_csv)
        series.append((r'$m = 2^{28}$', aggregate(df_m28)))
        fit_dfs.append(df_m28)

    size_to_time = fit_size_to_time(pd.concat(fit_dfs, ignore_index=True))

    generate_size_figure(series, os.path.join(FIG_DIR, 'latest_benchmark_size.pdf'),
                         size_to_time=size_to_time)

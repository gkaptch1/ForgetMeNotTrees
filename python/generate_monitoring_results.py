#!/usr/bin/env python3
"""Generate PDF figures for monitoring benchmark results."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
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
MONITORING_CSV = os.path.join(REPO_DIR, 'rust', 'results', 'monitoring.csv')
WORSTCASE_CSV = os.path.join(REPO_DIR, 'rust', 'results', 'monitoring-worstcase.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')


def load_raw(csv_path):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    df['proof_kb'] = df['proof_bytes'] / 1024.0
    return df


def aggregate(df):
    stats = df.groupby('n_leaves').agg(
        size_mean=('proof_kb', 'mean'),
        size_se=('proof_kb', lambda x: x.std() / np.sqrt(len(x))),
        vfy_mean=('verify_ms', 'mean'),
        vfy_se=('verify_ms', lambda x: x.std() / np.sqrt(len(x))),
    ).reset_index()
    return stats.sort_values('n_leaves')


def load_and_aggregate(csv_path):
    return aggregate(load_raw(csv_path))


def fit_size_to_time(*dfs):
    """Linear fit verify_ms ≈ a * proof_kb + b across the pooled raw points."""
    combined = pd.concat(dfs, ignore_index=True)
    a, b = np.polyfit(combined['proof_kb'].values, combined['verify_ms'].values, 1)
    return float(a), float(b)


def generate_size_only_figure(stats_mon, stats_wc, size_to_time, output_path):
    fig, ax_size = plt.subplots(1, 1, figsize=(5, 4))

    x_mon = stats_mon['n_leaves'].values / 1e6
    x_wc = stats_wc['n_leaves'].values / 1e6
    xlabel = 'Number of leaves (millions)'

    ax_size.errorbar(x_mon, stats_mon['size_mean'], yerr=stats_mon['size_se'],
                     marker='o', markersize=3, capsize=2, linewidth=1.2,
                     color='#1b9e77', label='Average case')
    ax_size.errorbar(x_wc, stats_wc['size_mean'], yerr=stats_wc['size_se'],
                     marker='s', markersize=3, capsize=2, linewidth=1.2,
                     color='#d95f02', label='Worst case')
    ax_size.set_xlabel(xlabel)
    ax_size.set_ylabel('Proof Size (KB)')
    ax_size.grid(True, alpha=0.3)
    ax_size.legend()

    # Right-hand verify-time axis, fitted linearly from the raw data.
    slope, intercept = size_to_time
    secax = ax_size.secondary_yaxis(
        'right',
        functions=(lambda s: slope * s + intercept,
                   lambda t: (t - intercept) / slope),
    )
    secax.set_ylabel('Verification Time (ms)')

    # Time milestone annotations (each epoch ≈ 10k leaves, every 30s)
    leaves_per_day = (86400 / 30) * 10000  # 28,800,000
    time_milestones = [
        ('1 day', leaves_per_day / 1e6),
        ('1 week', 7 * leaves_per_day / 1e6),
        ('2 weeks', 14 * leaves_per_day / 1e6),
        ('3 weeks', 21 * leaves_per_day / 1e6),
        ('4 weeks', 28 * leaves_per_day / 1e6),
    ]
    ymin, ymax = ax_size.get_ylim()
    for label, x_pos in time_milestones:
        ax_size.axvline(x_pos, linestyle='--', color='gray', alpha=0.5, linewidth=0.8)
        ax_size.text(x_pos, ymin + 0.95 * (ymax - ymin), label,
                     rotation=90, va='top', ha='right',
                     fontsize=7, color='gray')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure written to {output_path}")


if __name__ == '__main__':
    df_mon = load_raw(MONITORING_CSV)
    df_wc = load_raw(WORSTCASE_CSV)
    stats_mon = aggregate(df_mon)
    stats_wc = aggregate(df_wc)
    size_to_time = fit_size_to_time(df_mon, df_wc)
    generate_size_only_figure(stats_mon, stats_wc, size_to_time,
                              os.path.join(FIG_DIR, 'monitoring_benchmark_size.pdf'))

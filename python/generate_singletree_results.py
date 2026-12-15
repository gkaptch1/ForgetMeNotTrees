#!/usr/bin/env python3
"""Figure 2: proof sizes on one Forget-me-not tree (the base construction).

Reads the CSV that `virtual_bench --config src/bin/figure2_singletree_suite.json`
writes and draws four panels: membership and non-membership, varying m at
k = 2 (top) and varying k at one m (bottom). Verification time is linear in
proof size, so each panel carries a right-hand axis from one fit of
verify_ms against proof size over every row.

Usage:
    python3 python/generate_singletree_results.py \
        [--csv rust/results/figure2.csv] [--fig-dir figures]
"""

import argparse
import os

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
CSV_PATH = os.path.join(REPO_DIR, 'rust', 'results', 'figure2.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')

# Algorithm 1's membership proof opens the key's bits at every level; the
# bench calls it `membership_base` (its `membership` is the KT proof, which
# opens only the leaf's filter).
MEMBERSHIP = 'membership_base'
NONMEMBERSHIP = 'nonmembership'


def load_and_filter(csv_path):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    df = df[df['proof_type'].isin([MEMBERSHIP, NONMEMBERSHIP])].copy()
    df = df[df['k'].isin([2, 3, 4])].copy()
    df['log2_n'] = np.log2(df['n_leaves']).astype(int)
    df['proof_kb'] = df['proof_bytes'] / 1024.0
    return df


def compute_stats(df):
    stats = df.groupby(['log2_n', 'proof_type', 'm', 'k']).agg(
        size_mean=('proof_kb', 'mean'),
        size_std=('proof_kb', 'std'),
    ).reset_index()
    return stats


def k_panel_m(df):
    """The m the k panels hold fixed: the one m the k != 2 rows use."""
    ms = sorted(df[df['k'] != 2]['m'].unique())
    if len(ms) != 1:
        raise SystemExit(f'expected the k = 3, 4 rows at one m, found m = {ms}')
    return int(ms[0])


def _plot_m_comparison(ax, stats_k2, proof_type):
    """Varying-m lines at k = 2."""
    ms = sorted(stats_k2['m'].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(ms)))
    sub = stats_k2[stats_k2['proof_type'] == proof_type]
    for j, m_val in enumerate(ms):
        m_sub = sub[sub['m'] == m_val].sort_values('log2_n')
        ax.errorbar(
            m_sub['log2_n'], m_sub['size_mean'], yerr=m_sub['size_std'],
            label=f'$m = 2^{{{m_val}}}$', color=colors[j],
            marker='o', markersize=4, capsize=3, linewidth=1.5,
        )
    ax.set_xlabel(r'$\log_2(n)$')
    ax.set_ylabel('Proof Size (KB)')
    ax.set_xticks(sorted(sub['log2_n'].unique()))
    ax.grid(True, alpha=0.3)


def _plot_k_comparison(ax, stats, proof_type, m_fixed):
    """Varying-k lines at one m."""
    ks = sorted(stats['k'].unique())
    k_colors = ['#1b9e77', '#d95f02', '#7570b3']  # colorbrewer Dark2
    sub = stats[(stats['proof_type'] == proof_type) & (stats['m'] == m_fixed)]
    for j, k_val in enumerate(ks):
        k_sub = sub[sub['k'] == k_val].sort_values('log2_n')
        ax.errorbar(
            k_sub['log2_n'], k_sub['size_mean'], yerr=k_sub['size_std'],
            label=f'$k = {k_val}$', color=k_colors[j],
            marker='s', markersize=5, capsize=3, linewidth=1.5,
        )
    ax.set_xlabel(r'$\log_2(n)$')
    ax.set_ylabel('Proof Size (KB)')
    ax.set_xticks(sorted(sub['log2_n'].unique()))
    ax.grid(True, alpha=0.3)


def fit_size_to_time(df):
    """Linear fit verify_ms ≈ a * proof_kb + b across all rows."""
    a, b = np.polyfit(df['proof_kb'].values, df['verify_ms'].values, 1)
    r = np.corrcoef(df['proof_kb'].values, df['verify_ms'].values)[0, 1]
    print(f'verify_ms = {a:.5f} * KB + {b:.5f}  (r = {r:.4f}, {len(df)} rows)')
    return float(a), float(b)


def _add_verify_time_axis(ax, slope, intercept):
    forward = lambda s: slope * s + intercept
    inverse = lambda t: (t - intercept) / slope
    secax = ax.secondary_yaxis('right', functions=(forward, inverse))
    secax.set_ylabel('Verification Time (ms)')


def generate_figures(stats, df, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    stats_k2 = stats[stats['k'] == 2]
    m_fixed = k_panel_m(df)
    slope, intercept = fit_size_to_time(df)

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5))
    axes = axes.flatten()

    # Top pair: varying m (k = 2)
    _plot_m_comparison(axes[0], stats_k2, MEMBERSHIP)
    axes[0].set_title('Membership (varying $m$, $k=2$)')
    _plot_m_comparison(axes[1], stats_k2, NONMEMBERSHIP)
    axes[1].set_title('Non-membership (varying $m$, $k=2$)')

    # Bottom pair: varying k (one m)
    _plot_k_comparison(axes[2], stats, MEMBERSHIP, m_fixed)
    axes[2].set_title(f'Membership (varying $k$, $m=2^{{{m_fixed}}}$)')
    _plot_k_comparison(axes[3], stats, NONMEMBERSHIP, m_fixed)
    axes[3].set_title(f'Non-membership (varying $k$, $m=2^{{{m_fixed}}}$)')

    for ax in axes:
        _add_verify_time_axis(ax, slope, intercept)

    plt.tight_layout()
    # Widen the gap between the left and right column pairs.
    fig.subplots_adjust(wspace=0.35)

    # One legend centred over each row of subplots.
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    top_mid = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
    bot_mid = (axes[2].get_position().x0 + axes[3].get_position().x1) / 2
    top_y = axes[0].get_position().y1
    bot_y = axes[2].get_position().y1
    fig.legend(h1, l1, loc='lower center',
               ncol=len(l1), bbox_to_anchor=(top_mid, top_y + 0.06),
               frameon=False)
    fig.legend(h2, l2, loc='lower center',
               ncol=len(l2), bbox_to_anchor=(bot_mid, bot_y + 0.06),
               frameon=False)
    out_path = os.path.join(fig_dir, 'singletree_proof_size.pdf')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure written to {out_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--csv', default=CSV_PATH, help='virtual_bench CSV (default: %(default)s)')
    ap.add_argument('--fig-dir', default=FIG_DIR, help='output directory (default: %(default)s)')
    args = ap.parse_args()
    df = load_and_filter(args.csv)
    if df.empty:
        raise SystemExit(f'no {MEMBERSHIP} or {NONMEMBERSHIP} rows in {args.csv}')
    stats = compute_stats(df)
    generate_figures(stats, df, args.fig_dir)

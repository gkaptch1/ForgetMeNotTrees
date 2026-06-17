#!/usr/bin/env python3
"""Generate PDF figures for single-tree benchmark results (k=2)."""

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
CSV_PATH = os.path.join(REPO_DIR, 'rust', 'results', 'figure2.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')


def load_and_filter(csv_path):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    # Keep only membership/nonmembership proofs with k in {2,3,4}
    df = df[df['proof_type'].isin(['membership', 'nonmembership'])].copy()
    df = df[df['k'].isin([2, 3, 4])].copy()
    df['log2_n'] = np.log2(df['n_leaves']).astype(int)
    df['proof_kb'] = df['proof_bytes'] / 1024.0
    return df


def compute_stats(df):
    stats = df.groupby(['log2_n', 'proof_type', 'm', 'k']).agg(
        size_mean=('proof_kb', 'mean'),
        size_std=('proof_kb', 'std'),
        vfy_mean=('verify_ms', 'mean'),
        vfy_std=('verify_ms', 'std'),
        vfy_median=('verify_ms', 'median'),
        vfy_q25=('verify_ms', lambda x: x.quantile(0.25)),
        vfy_q75=('verify_ms', lambda x: x.quantile(0.75)),
    ).reset_index()
    return stats


def _plot_m_comparison(ax, stats_k2, proof_type, metric, ylabel):
    """Plot varying-m lines for k=2 on a given axis."""
    ms = sorted(stats_k2['m'].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(ms)))
    sub = stats_k2[stats_k2['proof_type'] == proof_type]
    for j, m_val in enumerate(ms):
        m_sub = sub[sub['m'] == m_val].sort_values('log2_n')
        if metric == 'size':
            ax.errorbar(
                m_sub['log2_n'], m_sub['size_mean'], yerr=m_sub['size_std'],
                label=f'$m = 2^{{{m_val}}}$', color=colors[j],
                marker='o', markersize=4, capsize=3, linewidth=1.5,
            )
        else:
            yerr_lo = m_sub['vfy_median'] - m_sub['vfy_q25']
            yerr_hi = m_sub['vfy_q75'] - m_sub['vfy_median']
            ax.errorbar(
                m_sub['log2_n'], m_sub['vfy_median'],
                yerr=[yerr_lo.values, yerr_hi.values],
                label=f'$m = 2^{{{m_val}}}$', color=colors[j],
                marker='o', markersize=4, capsize=3, linewidth=1.5,
            )
            ax.set_yscale('log')
    ax.set_xlabel(r'$\log_2(n)$')
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(sub['log2_n'].unique()))
    ax.grid(True, alpha=0.3, which='both' if metric == 'vfy' else 'major')


def _plot_k_comparison(ax, stats, proof_type, metric, ylabel, m_fixed=27):
    """Plot varying-k lines for fixed m on a given axis."""
    ks = sorted(stats['k'].unique())
    k_colors = ['#1b9e77', '#d95f02', '#7570b3']  # colorbrewer Dark2
    sub = stats[(stats['proof_type'] == proof_type) & (stats['m'] == m_fixed)]
    for j, k_val in enumerate(ks):
        k_sub = sub[sub['k'] == k_val].sort_values('log2_n')
        if metric == 'size':
            ax.errorbar(
                k_sub['log2_n'], k_sub['size_mean'], yerr=k_sub['size_std'],
                label=f'$k = {k_val}$', color=k_colors[j],
                marker='s', markersize=5, capsize=3, linewidth=1.5,
            )
        else:
            yerr_lo = k_sub['vfy_median'] - k_sub['vfy_q25']
            yerr_hi = k_sub['vfy_q75'] - k_sub['vfy_median']
            ax.errorbar(
                k_sub['log2_n'], k_sub['vfy_median'],
                yerr=[yerr_lo.values, yerr_hi.values],
                label=f'$k = {k_val}$', color=k_colors[j],
                marker='s', markersize=5, capsize=3, linewidth=1.5,
            )
            ax.set_yscale('log')
    ax.set_xlabel(r'$\log_2(n)$')
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(sub['log2_n'].unique()))
    ax.grid(True, alpha=0.3, which='both' if metric == 'vfy' else 'major')


def fit_size_to_time(df):
    """Linear fit verify_ms ≈ a * proof_kb + b across all raw points."""
    a, b = np.polyfit(df['proof_kb'].values, df['verify_ms'].values, 1)
    return float(a), float(b)


def _add_verify_time_axis(ax, slope, intercept, show_label):
    forward = lambda s: slope * s + intercept
    inverse = lambda t: (t - intercept) / slope
    secax = ax.secondary_yaxis('right', functions=(forward, inverse))
    if show_label:
        secax.set_ylabel('Verification Time (ms)')


def generate_figures(stats, df, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    stats_k2 = stats[stats['k'] == 2]
    slope, intercept = fit_size_to_time(df)

    for metric, ylabel, filename in [
        ('size', 'Proof Size (KB)', 'singletree_proof_size.pdf'),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 5.5))
        axes = axes.flatten()

        # Top pair: varying m (k=2)
        _plot_m_comparison(axes[0], stats_k2, 'membership', metric, ylabel)
        axes[0].set_title('Membership (varying $m$, $k=2$)')
        _plot_m_comparison(axes[1], stats_k2, 'nonmembership', metric, ylabel)
        axes[1].set_title('Non-membership (varying $m$, $k=2$)')
        # if metric == 'size':
        #     axes[1].set_yscale('log')
        #     axes[1].grid(True, alpha=0.3, which='both')

        # Bottom pair: varying k (m=27)
        _plot_k_comparison(axes[2], stats, 'membership', metric, ylabel)
        axes[2].set_title('Membership (varying $k$, $m=2^{27}$)')
        _plot_k_comparison(axes[3], stats, 'nonmembership', metric, ylabel)
        axes[3].set_title('Non-membership (varying $k$, $m=2^{27}$)')

        if metric == 'size':
            # Verify time is linear in proof size (r ≈ 0.9997 globally);
            # attach a right-hand verify-time axis (with label) to every
            # subplot.
            for ax in axes:
                _add_verify_time_axis(ax, slope, intercept, show_label=True)

        plt.tight_layout()
        # Widen the gap between the left and right column pairs.
        fig.subplots_adjust(wspace=0.35)

        # Separate legends centered over each row of subplots
        # Compute positions from actual axis positions after tight_layout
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
        out_path = os.path.join(fig_dir, filename)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"Figure written to {out_path}")


if __name__ == '__main__':
    df = load_and_filter(CSV_PATH)
    stats = compute_stats(df)
    generate_figures(stats, df, FIG_DIR)

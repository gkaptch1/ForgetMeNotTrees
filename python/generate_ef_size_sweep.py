#!/usr/bin/env python3
"""Generate PDF figure for EF size sweep results."""

import argparse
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
DEFAULT_CSV = os.path.join(REPO_DIR, 'rust', 'results', 'ef_size_sweep.csv')
FIG_DIR = os.path.join(REPO_DIR, 'figures')

ANNOTATE_M = 27
ANNOTATE_NS = [2**12, 2**13, 2**14, 2**15, 2**16]


def load_and_aggregate(csv_path):
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    df['size_kb'] = df['ef_size_bytes'] / 1024.0
    agg = {
        'size_mean': ('size_kb', 'mean'),
        'size_std': ('size_kb', 'std'),
        'count': ('size_kb', 'count'),
    }
    if 'bits_per_n' in df.columns:
        agg['rate_mean'] = ('bits_per_n', 'mean')
    stats = df.groupby(['m', 'n']).agg(**agg).reset_index()
    stats['size_se'] = stats['size_std'] / np.sqrt(stats['count'])
    return stats.sort_values(['m', 'n'])


def generate_figure(stats, output_path):
    fig, ax = plt.subplots(figsize=(6, 4))

    ms = sorted(stats['m'].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(ms)))
    for i, m_val in enumerate(ms):
        sub = stats[stats['m'] == m_val]
        ax.errorbar(sub['n'], sub['size_mean'], yerr=sub['size_se'],
                     marker='o', markersize=3, capsize=2, linewidth=1.2,
                     color=colors[i],
                     label=f'$m = 2^{{{m_val}}}$')

    if 'rate_mean' in stats.columns and ANNOTATE_M in ms:
        sub = stats[stats['m'] == ANNOTATE_M]
        for n_val in ANNOTATE_NS:
            row = sub[sub['n'] == n_val]
            if row.empty:
                continue
            x = float(row['n'].iloc[0])
            y = float(row['size_mean'].iloc[0])
            rate = float(row['rate_mean'].iloc[0])
            if (n_val == 2**16):
                ax.annotate(f'{round(rate)} bits/leaf',
                            xy=(x, y), xytext=(-45, 10),
                            textcoords='offset points',
                            fontsize=8, ha='center',
                            arrowprops=dict(arrowstyle='-', color='gray',
                                            lw=0.5, alpha=0.6))
            else:
                ax.annotate(f'{round(rate)} bits/leaf',
                            xy=(x, y), xytext=(-20, 45),
                            textcoords='offset points',
                            fontsize=8, ha='center',
                            arrowprops=dict(arrowstyle='-', color='gray',
                                            lw=0.5, alpha=0.6))

    ax.set_xscale('log', base=2)
    ax.set_xlabel('Number of elements ($n$)')
    ax.set_ylabel('Compressed size (KB)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure written to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot EF size sweep results')
    parser.add_argument('csv', nargs='?', default=DEFAULT_CSV,
                        help='Path to EF size sweep CSV (default: rust/results/ef_size_sweep.csv)')
    args = parser.parse_args()

    stats = load_and_aggregate(args.csv)
    generate_figure(stats, os.path.join(FIG_DIR, 'ef_size_sweep.pdf'))

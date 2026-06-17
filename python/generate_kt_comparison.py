#!/usr/bin/env python3
"""Generate scatter plot comparing WhatsApp KT proof sizes vs ours."""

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

DATASETS = [
    ('kt_compare_oct_verify.csv', 'kt_comparison_oct.pdf'),
    ('kt_compare_feb_verify.csv', 'kt_comparison_feb.pdf'),
]


def plot_dataset(csv_path, out_path):
    df = pd.read_csv(csv_path).rename(columns={
        'whatsapp_proof_kb': 'whatsapp_kb',
        'our_proof_kb': 'ours_kb',
    })

    # Normalize epochs to start at 0
    df['epoch'] = df['epoch'] - df['epoch'].min()

    os.makedirs(FIG_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(df['epoch'], df['whatsapp_kb'], s=3, alpha=0.5,
               color='#d95f02', label='WhatsApp KT', zorder=2)
    ax.scatter(df['epoch'], df['ours_kb'], s=3, alpha=0.5,
               color='#1b9e77', label='Ours', zorder=2)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Proof Size (KB)')
    ax.set_yscale('log')
    ax.legend(markerscale=4, loc='center right')
    ax.grid(True, alpha=0.3, which='both')

    # Pad x-axis to make room for annotations
    x_max = df['epoch'].max()
    ax.set_xlim(left=None, right=x_max * 1.18)

    # Annotation: min/max range bars off to the right side
    bar_x = x_max * 1.06  # position just past the data

    for series, color, label in [
        ('whatsapp_kb', '#d95f02', 'WhatsApp KT'),
        ('ours_kb', '#1b9e77', 'Ours'),
    ]:
        lo, hi = df[series].min(), df[series].max()
        mid = (lo * hi) ** 0.5  # geometric mean for log scale centering
        # Vertical bar with caps
        ax.plot([bar_x, bar_x], [lo, hi], color=color, linewidth=1.5,
                clip_on=False, zorder=5)
        ax.plot([bar_x - x_max * 0.008, bar_x + x_max * 0.008], [lo, lo],
                color=color, linewidth=1.5, clip_on=False, zorder=5)
        ax.plot([bar_x - x_max * 0.008, bar_x + x_max * 0.008], [hi, hi],
                color=color, linewidth=1.5, clip_on=False, zorder=5)
        # Min/max labels
        ax.text(bar_x + x_max * 0.015, hi, f'{hi:.0f}',
                va='center', ha='left', fontsize=7, color=color, clip_on=False)
        ax.text(bar_x + x_max * 0.015, lo, f'{lo:.0f}',
                va='center', ha='left', fontsize=7, color=color, clip_on=False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure written to {out_path}")


if __name__ == '__main__':
    os.makedirs(FIG_DIR, exist_ok=True)
    for csv_name, pdf_name in DATASETS:
        plot_dataset(os.path.join(RESULTS_DIR, csv_name),
                     os.path.join(FIG_DIR, pdf_name))

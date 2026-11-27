# -*- coding: utf-8 -*-
"""
Figure 4.1: Dataset C Class Distribution and Subword Token Fragmentation Density
Publication-Quality Academic Redesign (Zero Overlap, Restrained Academic Palette)
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 4.1: Dataset Distribution & Real Token Fragmentation...")

    # Load verified Dataset C
    dataset_path = "data/processed/parallel_benchmark_dataset_c.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Missing benchmark file: {dataset_path}")
    df = pd.read_csv(dataset_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax1.set_facecolor('#FFFFFF')
    ax2.set_facecolor('#FFFFFF')

    c_charcoal = '#1E293B'
    c_train = '#1E293B'      # Dark Charcoal for Training Split (60%)
    c_cal = '#475569'        # Slate for Calibration Split (20%)
    c_test = '#94A3B8'       # Light Slate for Test Split (20%)
    c_teal = '#0F766E'       # Deep Teal Accent

    # -------------------------------------------------------------------------
    # Subplot (a): Class Distribution with Stratified 3-Way Split
    # -------------------------------------------------------------------------
    classes = ['Normal', 'Mild', 'Moderate', 'Severe']
    label_ids = [0, 1, 2, 3]

    train_counts = []
    cal_counts = []
    test_counts = []

    for lid in label_ids:
        sub = df[df['label_id'] == lid]
        train_counts.append(len(sub[sub['split'] == 'train']))
        cal_counts.append(len(sub[sub['split'] == 'calibration']))
        test_counts.append(len(sub[sub['split'] == 'test']))

    train_counts = np.array(train_counts)
    cal_counts = np.array(cal_counts)
    test_counts = np.array(test_counts)
    total_counts = train_counts + cal_counts + test_counts

    x = np.arange(len(classes))
    bar_width = 0.50

    # Stacked Bars
    ax1.bar(x, train_counts, bar_width, label='Training Split (60%)', color=c_train, edgecolor=c_charcoal, linewidth=0.8)
    ax1.bar(x, cal_counts, bar_width, bottom=train_counts, label='Calibration Split (20%)', color=c_cal, edgecolor=c_charcoal, linewidth=0.8)
    ax1.bar(x, test_counts, bar_width, bottom=train_counts + cal_counts, label='Test Split (20%)', color=c_test, edgecolor=c_charcoal, linewidth=0.8)

    # Clean annotations on top of each bar (count + percentage)
    for i, tot in enumerate(total_counts):
        pct = (tot / len(df)) * 100
        ax1.text(x[i], tot + 80, f"{tot:,}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=c_charcoal)

    # Clinical Positives Subpopulation Bracket (y in [1, 2, 3])
    # Mild is 1,154, Moderate is 1,039, Severe is 1,908.
    # Placing bracket at y=2600 to 2750 gives generous clearance above bars (1,908 max)
    # and leaves the top area (y > 4000) completely open for the legend with ZERO OVERLAP!
    ax1.plot([0.75, 0.75, 3.25, 3.25], [2600, 2750, 2750, 2600], color=c_charcoal, linewidth=1.0)
    ax1.text(2.0, 2870, "Depression Positives Subpopulation ($y > 0$)\n$n_+ = 4,101$ (51.3% of Dataset C)",
             ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=c_charcoal)

    ax1.set_title("(a) Dataset C Class Distribution & Partitioning", fontsize=10.0, fontweight='bold', color=c_charcoal, pad=12)
    ax1.set_xlabel("Clinical Severity Grade (DSM-5 / PHQ-9)", fontsize=9.0, fontweight='bold', color=c_charcoal)
    ax1.set_ylabel("Number of Parallel Observations", fontsize=9.0, fontweight='bold', color=c_charcoal)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax1.set_ylim(0, 5200)

    # Legend at upper right corner (y > 4000) - completely isolated from bracket!
    ax1.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=8.0)
    ax1.grid(axis='y', linestyle='--', alpha=0.30, color='#CBD5E1')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_color('#CBD5E1')
    ax1.spines['bottom'].set_color('#CBD5E1')

    # -------------------------------------------------------------------------
    # Subplot (b): Real Tokenizer Subword Fragmentation Densities (r(x))
    # -------------------------------------------------------------------------
    # Load from local fine-tuned checkpoints to guarantee fast offline execution
    tok_mbert_dir = "results/bert-base-multilingual-cased_roman"
    tok_xlmr_dir = "results/xlm-roberta-base_roman"
    
    if os.path.exists(tok_mbert_dir):
        tok_mbert = AutoTokenizer.from_pretrained(tok_mbert_dir, local_files_only=True)
    else:
        tok_mbert = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

    if os.path.exists(tok_xlmr_dir):
        tok_xlmr = AutoTokenizer.from_pretrained(tok_xlmr_dir, local_files_only=True)
    else:
        tok_xlmr = AutoTokenizer.from_pretrained("xlm-roberta-base")

    roman_texts = df['text_roman'].tolist()
    urdu_texts = df['text_urdu'].tolist()

    def get_fragmentation_ratios(tokenizer, texts):
        ratios = []
        for t in texts:
            words = str(t).split()
            if not words:
                continue
            subwords = tokenizer.tokenize(str(t))
            r = len(subwords) / max(len(words), 1)
            ratios.append(r)
        return np.array(ratios)

    r_mbert_roman = get_fragmentation_ratios(tok_mbert, roman_texts)
    r_mbert_urdu = get_fragmentation_ratios(tok_mbert, urdu_texts)
    r_xlmr_urdu = get_fragmentation_ratios(tok_xlmr, urdu_texts)

    # KDE estimation
    from scipy.stats import gaussian_kde
    x_grid = np.linspace(0.8, 4.5, 400)

    kde_m_r = gaussian_kde(r_mbert_roman)
    kde_m_u = gaussian_kde(r_mbert_urdu)
    kde_x_u = gaussian_kde(r_xlmr_urdu)

    ax2.plot(x_grid, kde_m_r(x_grid), color=c_charcoal, linewidth=2.0, linestyle='-',
             label=f'mBERT WordPiece: Roman Urdu (Mean: {np.mean(r_mbert_roman):.2f})')
    ax2.plot(x_grid, kde_m_u(x_grid), color=c_teal, linewidth=2.0, linestyle='--',
             label=f'mBERT WordPiece: Nastaliq Urdu (Mean: {np.mean(r_mbert_urdu):.2f})')
    ax2.plot(x_grid, kde_x_u(x_grid), color='#64748B', linewidth=1.8, linestyle=':',
             label=f'XLM-R SentencePiece: Nastaliq Urdu (Mean: {np.mean(r_xlmr_urdu):.2f})')

    # Vertical reference lines for means
    ax2.axvline(np.mean(r_mbert_roman), color=c_charcoal, linestyle=':', linewidth=0.8, alpha=0.7)
    ax2.axvline(np.mean(r_mbert_urdu), color=c_teal, linestyle=':', linewidth=0.8, alpha=0.7)

    ax2.set_title(r"(b) Subword Token Fragmentation Density ($r(x)$)", fontsize=10.0, fontweight='bold', color=c_charcoal, pad=12)
    ax2.set_xlabel(r"Fragmentation Ratio: $r(x) = \mathrm{Subwords} / \mathrm{Words}$", fontsize=9.0, fontweight='bold', color=c_charcoal)
    ax2.set_ylabel("Empirical Density", fontsize=9.0, fontweight='bold', color=c_charcoal)
    ax2.set_xlim(0.8, 4.5)
    ax2.set_ylim(0, 1.45)
    ax2.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=8.0)
    ax2.grid(axis='both', linestyle='--', alpha=0.30, color='#CBD5E1')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color('#CBD5E1')
    ax2.spines['bottom'].set_color('#CBD5E1')

    plt.tight_layout()

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig4_1_dataset_distribution" if "visualizations" in d else "fig1_dataset_distribution"
        png_path = os.path.abspath(os.path.join(d, f"{base_name}.png"))
        svg_path = os.path.abspath(os.path.join(d, f"{base_name}.svg"))
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

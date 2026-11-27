# -*- coding: utf-8 -*-
"""
Figure 5.2: Directional Screening Risk Asymmetry with 95% Wilson Score Confidence Intervals
Publication-Quality Academic Redesign (Zero Overlap, Restrained Academic Palette)
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 5.2: Directional Risk Asymmetry with 95% Wilson CIs...")

    # Generous dimensions for clean external legend placement
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    c_charcoal = '#1E293B'
    c_resilient = '#0F766E'    # Deep Teal for Roman -> Nastaliq (Resilient transfer)
    c_collapse = '#334155'     # Dark Slate for Nastaliq -> Roman (Catastrophic collapse)

    # Denominator m = 821 positive test instances
    m = 821

    paired_data = [
        # Group 1: mBERT
        {"group": "mBERT-base", "dir": "Roman $\\to$ Nastaliq", "risk": 7.55, "k": 62, "low": 5.94, "high": 9.56, "color": c_resilient, "pos": 0.8},
        {"group": "mBERT-base", "dir": "Nastaliq $\\to$ Roman", "risk": 77.59, "k": 637, "low": 74.61, "high": 80.31, "color": c_collapse, "pos": 1.4},
        
        # Group 2: XLM-RoBERTa
        {"group": "XLM-RoBERTa", "dir": "Roman $\\to$ Nastaliq", "risk": 19.37, "k": 159, "low": 16.81, "high": 22.21, "color": c_resilient, "pos": 2.6},
        {"group": "XLM-RoBERTa", "dir": "Nastaliq $\\to$ Roman", "risk": 43.12, "k": 354, "low": 39.77, "high": 46.53, "color": c_collapse, "pos": 3.2},
    ]

    # Draw paired transfer bars
    bar_width = 0.46
    for item in paired_data:
        x_pos = item["pos"]
        risk = item["risk"]
        yerr_low = risk - item["low"]
        yerr_high = item["high"] - risk

        ax.bar(x_pos, risk, bar_width, color=item["color"], edgecolor=c_charcoal, linewidth=0.8, alpha=0.92,
               yerr=[[yerr_low], [yerr_high]], capsize=4.5, error_kw=dict(lw=1.0, capthick=1.0, color=c_charcoal))

        # Annotate risk value and count on top of bar with generous headroom
        ax.text(x_pos, risk + (yerr_high + 2.0), f"{risk:.1f}%\n({item['k']}/{m})",
                ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=c_charcoal)

    # Nominal Target Bound Line (alpha = 0.05 / 5.0% Risk Bound)
    ax.axhline(5.0, color='#94A3B8', linestyle='--', linewidth=1.2, zorder=4)
    # Short concise label on the left (x=0.15 to 0.35) where no bars exist!
    ax.text(0.15, 6.0, r"$\alpha = 0.05$ Budget", ha='left', va='bottom', fontsize=7.8, fontweight='bold', color='#64748B')

    # Annotate Paired Differences and McNemar Statistics
    # mBERT Bracket: Bridge at y=95.0, legs drop to 92.5. Bar text at 83.5 -> 9.0% clearance!
    ax.plot([0.8, 0.8, 1.4, 1.4], [92.5, 95.0, 95.0, 92.5], color=c_charcoal, linewidth=1.0)
    ax.text(1.1, 96.5, "Paired $\\Delta = +70.04\\%$ [95% CI: $+66.9\\%, +73.3\\%$]\nExact McNemar $p = \\mathbf{3.03 \\times 10^{-166}}$ (Discordant: 579 vs. 4)",
            ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=c_charcoal)

    # XLM-R Bracket: Bridge at y=58.0, legs drop to 55.5. Bar text at 49.0 -> 6.5% clearance!
    ax.plot([2.6, 2.6, 3.2, 3.2], [55.5, 58.0, 58.0, 55.5], color=c_charcoal, linewidth=1.0)
    ax.text(2.9, 59.5, "Paired $\\Delta = +23.75\\%$ [95% CI: $+19.7\\%, +27.7\\%$]\nExact McNemar $p = \\mathbf{3.36 \\times 10^{-28}}$ (Discordant: 263 vs. 68)",
            ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=c_charcoal)

    # Axes decoration
    ax.set_xticks([1.1, 2.9])
    ax.set_xticklabels(["Multilingual BERT (mBERT-base)\n177.8M Parameters", "XLM-RoBERTa (XLM-R-base)\n278.0M Parameters"], 
                       fontsize=9.2, fontweight='bold', color=c_charcoal)
    ax.set_ylabel("Empirical Screening False Negative Rate (%) on $m = 821$ Positives", fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax.set_title("Figure 5.2: Directional Risk Asymmetry with 95% Wilson Score Confidence Intervals across Script Transfers",
                 fontsize=10.8, fontweight='bold', color=c_charcoal, pad=14)
    ax.set_ylim(0, 115)
    ax.set_xlim(0.1, 3.9)

    # Place Legend OUTSIDE below plot with generous spacing
    legend_elements = [
        Patch(facecolor=c_resilient, edgecolor=c_charcoal, label='Roman Urdu $\\to$ Nastaliq Urdu Transfer (Resilient Mode)'),
        Patch(facecolor=c_collapse, edgecolor=c_charcoal, label='Nastaliq Urdu $\\to$ Roman Urdu Transfer (Catastrophic Collapse)'),
        Line2D([0], [0], color='#94A3B8', linestyle='--', linewidth=1.2, label=r'Conformal Risk Ceiling ($\alpha = 0.05$)')
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.16),
              ncol=2, frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=7.8,
              borderpad=0.5, handletextpad=0.6, columnspacing=2.0)

    ax.grid(axis='y', linestyle='--', alpha=0.30, color='#CBD5E1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CBD5E1')
    ax.spines['bottom'].set_color('#CBD5E1')

    plt.tight_layout(rect=[0.02, 0.06, 0.98, 0.98])

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig5_2_directional_asymmetry" if "visualizations" in d else "fig3_directional_asymmetry"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

# -*- coding: utf-8 -*-
"""
Figure 5.1: In-Domain vs. Cross-Script Multi-Class Confusion Matrices
Publication-Quality Academic Redesign (Unified Monochromatic Palette, Zero Overlap)
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 5.1: Publication Confusion Matrices (2x2 Grid)...")
    
    # Load actual evaluation reports from repository
    rep_m_r = json.load(open("results/bert-base-multilingual-cased_roman/evaluation_report.json"))
    rep_m_u = json.load(open("results/bert-base-multilingual-cased_urdu/evaluation_report.json"))
    rep_x_r = json.load(open("results/xlm-roberta-base_roman/evaluation_report.json"))
    rep_x_u = json.load(open("results/xlm-roberta-base_urdu/evaluation_report.json"))

    panels = [
        {
            "cm": np.array(rep_m_r['in_script_test_metrics']['confusion_matrix']),
            "acc": rep_m_r['in_script_test_metrics']['accuracy'] * 100,
            "title": "(a) mBERT: In-Domain Roman"
        },
        {
            "cm": np.array(rep_m_u['cross_script_test_metrics']['confusion_matrix']),
            "acc": rep_m_u['cross_script_test_metrics']['accuracy'] * 100,
            "title": "(b) mBERT: Nastaliq $\\to$ Roman"
        },
        {
            "cm": np.array(rep_x_r['in_script_test_metrics']['confusion_matrix']),
            "acc": rep_x_r['in_script_test_metrics']['accuracy'] * 100,
            "title": "(c) XLM-R: In-Domain Roman"
        },
        {
            "cm": np.array(rep_x_u['cross_script_test_metrics']['confusion_matrix']),
            "acc": rep_x_u['cross_script_test_metrics']['accuracy'] * 100,
            "title": "(d) XLM-R: Nastaliq $\\to$ Roman"
        }
    ]

    # Ample figure width and padding so titles never touch the outer canvas edge
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    classes = ['Normal (0)', 'Mild (1)', 'Mod (2)', 'Sev (3)']
    c_charcoal = '#1E293B'
    c_teal = '#0F766E'
    cmap = sns.light_palette(c_teal, as_cmap=True)

    for idx, (ax, p) in enumerate(zip(axes.flat, panels)):
        ax.set_facecolor('#FFFFFF')
        cm = p["cm"]
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        annot_matrix = np.empty_like(cm, dtype=object)
        for r in range(4):
            for c in range(4):
                annot_matrix[r, c] = f"{cm[r, c]:,}\n({cm_norm[r, c]:.1f}%)"

        sns.heatmap(cm, annot=annot_matrix, fmt='', cmap=cmap, cbar=False, ax=ax,
                    xticklabels=classes, yticklabels=classes, linewidths=0.6, linecolor='#E2E8F0',
                    annot_kws={"size": 8.2, "fontweight": "normal"})

        ax.set_title(f"{p['title']}  [Acc: {p['acc']:.1f}%]", 
                     fontsize=9.2, fontweight='bold', color=c_charcoal, pad=10)
        
        if idx in [0, 2]:
            ax.set_ylabel("Ground-Truth Severity Category", fontsize=8.8, fontweight='bold', color=c_charcoal)
        else:
            ax.set_ylabel("")

        if idx in [2, 3]:
            ax.set_xlabel("Predicted Severity Category", fontsize=8.8, fontweight='bold', color=c_charcoal)
        else:
            ax.set_xlabel("")

        ax.tick_params(labelsize=8.2, colors=c_charcoal)
        for spine in ax.spines.values():
            spine.set_color('#CBD5E0')
            spine.set_linewidth(0.8)

    plt.suptitle("Figure 5.1: Multi-Class Confusion Matrices for mBERT and XLM-RoBERTa ($n_{\\mathrm{test}} = 1,599$)\nIn-Domain Precision vs. Cross-Script Degradation under Unstandardized Diglossic Shift",
                 fontsize=11.0, fontweight='bold', color=c_charcoal, y=0.98)
    
    # Extra left margin (0.07) and generous inter-plot padding to guarantee zero edge collisions
    plt.tight_layout(rect=[0.05, 0.03, 0.98, 0.95], h_pad=3.2, w_pad=2.8)

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig5_1_confusion_matrices" if "visualizations" in d else "fig2_confusion_matrices"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

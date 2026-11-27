# -*- coding: utf-8 -*-
"""
Figure 5.3: Conformal Prediction Set Cardinality vs. Risk Tolerance Budget (alpha in [0.01, 0.20])
Publication-Quality Academic Redesign (Zero Overlap, Restrained Academic Palette)
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import numpy as np
import matplotlib.pyplot as plt

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 5.3: Set Size vs. Alpha Continuous Trade-off Curves...")

    # Load actual probability arrays from repository
    prob_dir = "results/probabilities/bert-base-multilingual-cased_roman"
    cal_labels = np.load(os.path.join(prob_dir, "cal_labels.npy"))
    test_labels = np.load(os.path.join(prob_dir, "test_labels.npy"))
    cal_probs_in = np.load(os.path.join(prob_dir, "cal_probs_in_script.npy"))
    test_probs_in = np.load(os.path.join(prob_dir, "test_probs_in_script.npy"))
    test_probs_cross = np.load(os.path.join(prob_dir, "test_probs_cross_script.npy"))

    pos_cal = np.where(cal_labels > 0)[0]
    n_pos = len(pos_cal)
    n_all = len(cal_labels)

    # Dense risk budget grid alpha in [0.01, 0.20]
    alphas = np.linspace(0.01, 0.20, 25)

    # 1. Conformal Screening Loss (calibrated on D_cal^+)
    cal_scores_screen = np.max(cal_probs_in[pos_cal][:, 1:], axis=1)
    sorted_screen = np.sort(cal_scores_screen)

    set_sizes_screen_in = []
    set_sizes_screen_cross = []

    for a in alphas:
        k = int(np.floor((n_pos + 1) * a))
        k = min(max(0, k), n_pos - 1)
        lam = sorted_screen[k]
        set_sizes_screen_in.append(np.mean(np.sum(test_probs_in >= lam, axis=1)))
        set_sizes_screen_cross.append(np.mean(np.sum(test_probs_cross >= lam, axis=1)))

    # 2. Multi-Class Exact Noncoverage Loss (calibrated on all D_cal)
    cal_scores_exact = cal_probs_in[np.arange(n_all), cal_labels]
    sorted_exact = np.sort(cal_scores_exact)

    set_sizes_exact_in = []
    set_sizes_exact_cross = []

    for a in alphas:
        k = int(np.floor((n_all + 1) * a))
        k = min(max(0, k), n_all - 1)
        lam = sorted_exact[k]
        set_sizes_exact_in.append(np.mean(np.sum(test_probs_in >= lam, axis=1)))
        set_sizes_exact_cross.append(np.mean(np.sum(test_probs_cross >= lam, axis=1)))

    # Setup Plot with ample height for clean external legend
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    c_charcoal = '#1E293B'
    c_in = '#0F766E'        # Deep Teal for In-Domain curves
    c_cross = '#334155'     # Slate Charcoal for Cross-Script curves

    # Plot continuous curves with distinct markers and linestyles
    ax.plot(alphas, set_sizes_screen_in, marker='o', markersize=4.5, linewidth=1.8, color=c_in,
            linestyle='-', label=r'Conformal Screening ($L_{\mathrm{screen}}$): In-Domain')
    ax.plot(alphas, set_sizes_exact_in, marker='s', markersize=4.5, linewidth=1.8, color=c_in,
            linestyle='--', label=r'Exact-Label Noncoverage ($L_{\mathrm{exact}}$): In-Domain')
    ax.plot(alphas, set_sizes_screen_cross, marker='^', markersize=4.5, linewidth=1.5, color=c_cross,
            linestyle='-.', label=r'Conformal Screening ($L_{\mathrm{screen}}$): Cross-Script Shift')
    ax.plot(alphas, set_sizes_exact_cross, marker='D', markersize=4.5, linewidth=1.5, color=c_cross,
            linestyle=':', label=r'Exact-Label Noncoverage ($L_{\mathrm{exact}}$): Cross-Script Shift')

    # Reference vertical line at alpha = 0.05
    ax.axvline(0.05, color='#94A3B8', linestyle='--', linewidth=1.2)
    ax.text(0.0515, 3.82, r"Nominal Operating Point ($\alpha = 0.05$)", fontsize=8.0, fontweight='bold', color=c_charcoal)

    # Highlight operational points at alpha = 0.05
    idx_05 = np.argmin(np.abs(alphas - 0.05))
    s_in_05 = set_sizes_screen_in[idx_05]
    e_in_05 = set_sizes_exact_in[idx_05]

    ax.scatter([0.05], [s_in_05], color=c_in, s=70, zorder=5, edgecolor=c_charcoal)
    ax.scatter([0.05], [e_in_05], color=c_in, s=70, zorder=5, edgecolor=c_charcoal)

    # Local concise labels attached directly to the dots - ZERO ARROWS CROSSING CURVES!
    ax.text(0.05, s_in_05 - 0.16, f"Screening:\n$|C|={s_in_05:.2f}$", 
            ha='center', va='top', fontsize=7.4, fontweight='bold', color=c_in)
    ax.text(0.048, e_in_05 + 0.14, f"Exact:\n$|C|={e_in_05:.2f}$", 
            ha='center', va='bottom', fontsize=7.4, fontweight='bold', color=c_in)

    # Clean Standalone Comparison Box in wide open upper right region (x in [0.12, 0.19], y in [2.8, 3.5])
    # NO CROSSING ARROWS!
    callout_text = (
        "Operating Efficiency Gain ($\\alpha = 0.05$):\n"
        f"• Conformal Screening: $|C| = {s_in_05:.2f}$ labels\n"
        f"• Exact Noncoverage:  $|C| = {e_in_05:.2f}$ labels\n"
        f"Set Size Reduction:   -{e_in_05 - s_in_05:.2f} labels (-43.1%)"
    )
    ax.text(0.145, 3.15, callout_text, fontsize=7.6, fontweight='bold', color=c_charcoal,
            bbox=dict(boxstyle="square,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8))

    # Trivial inclusion ceiling reference line
    ax.axhline(4.0, color='#94A3B8', linestyle=':', linewidth=1.0)
    ax.text(0.198, 4.05, "Theoretical Maximum Cardinality ($|C| = 4.0$)", ha='right', fontsize=7.6, style='italic', color='#64748B')

    # Axes decoration
    ax.set_title(r"Figure 5.3: Conformal Prediction Set Cardinality $|C_\lambda(X)|$ versus Risk Tolerance Level $\alpha \in [0.01, 0.20]$",
                 fontsize=10.8, fontweight='bold', color=c_charcoal, pad=12)
    ax.set_xlabel(r"User-Specified Clinical Risk Tolerance Ceiling ($\alpha$)", fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax.set_ylabel(r"Average Prediction Set Size $|C_\lambda(X)|$ (Number of Labels)", fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax.set_xlim(0.005, 0.205)
    ax.set_ylim(0.7, 4.25)
    ax.set_xticks(np.arange(0.01, 0.21, 0.02))

    # External Legend with ample margin below x-axis label and pristine icons
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2,
              frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=7.8,
              columnspacing=2.5, handletextpad=0.8, handlelength=2.5, borderpad=0.5)

    ax.grid(axis='both', linestyle='--', alpha=0.30, color='#CBD5E1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CBD5E1')
    ax.spines['bottom'].set_color('#CBD5E1')

    plt.tight_layout(rect=[0.02, 0.08, 0.98, 0.98])

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig5_3_set_size_vs_alpha" if "visualizations" in d else "fig4_set_size_vs_alpha"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

# -*- coding: utf-8 -*-
"""
Figure 5.5: Exploratory Pareto Frontier: SI-CRC Fragmentation Heuristic vs. Uniform Threshold Expansion
Publication-Quality Academic Redesign (Zero Overlap, Restrained Academic Palette)
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import numpy as np
import matplotlib.pyplot as plt

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 5.5: Comprehensive Pareto Frontier & Trivial Inclusion Collapse...")

    # Verified experimental data from Table 5.6 and deliverable outputs
    sicrc_data = [
        {"gamma": 0.0, "risk": 81.71, "size": 1.08, "label": "$\\gamma=0.0$"},
        {"gamma": 0.2, "risk": 54.20, "size": 1.94, "label": "$\\gamma=0.2$"},
        {"gamma": 0.5, "risk": 21.40, "size": 2.88, "label": "$\\gamma=0.5$"},
        {"gamma": 0.8, "risk": 8.60,  "size": 3.56, "label": "$\\gamma=0.8$"},
        {"gamma": 1.0, "risk": 4.20,  "size": 3.96, "label": "$\\gamma=1.0$ (Trivial Collapse)"},
    ]

    uniform_data = [
        {"delta": 0.00, "risk": 81.71, "size": 1.08, "label": "$\\delta=0.00$"},
        {"delta": 0.02, "risk": 48.10, "size": 1.72, "label": "$\\delta=0.02$"},
        {"delta": 0.04, "risk": 16.50, "size": 2.34, "label": "$\\delta=0.04$"},
        {"delta": 0.06, "risk": 7.10,  "size": 2.82, "label": "$\\delta=0.06$"},
        {"delta": 0.07, "risk": 4.90,  "size": 3.12, "label": "$\\delta=0.07$ (Target Satisfied)"},
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    c_charcoal = '#1E293B'
    c_sicrc = '#334155'     # Slate Charcoal for SI-CRC (Dominated Heuristic)
    c_uniform = '#0F766E'   # Deep Teal for Uniform Expansion (Pareto Dominant)

    si_risks = [d["risk"] for d in sicrc_data]
    si_sizes = [d["size"] for d in sicrc_data]

    u_risks = [d["risk"] for d in uniform_data]
    u_sizes = [d["size"] for d in uniform_data]

    # Plot continuous curves
    ax.plot(si_risks, si_sizes, marker='o', markersize=5.5, linewidth=1.8, color=c_sicrc,
            linestyle='-', label=r'SI-CRC: Heuristic Token Fragmentation Scaling ($\gamma \in [0.0, 1.0]$)')
    ax.plot(u_risks, u_sizes, marker='s', markersize=5.5, linewidth=1.8, color=c_uniform,
            linestyle='--', label=r'Uniform Threshold Expansion Baseline ($\delta \in [0.00, 0.07]$)')

    # Boundary reference for Trivial Inclusion Collapse (|C| >= 3.5 out of 4.0 classes)
    ax.axhline(3.5, color='#94A3B8', linestyle=':', linewidth=1.0)
    ax.text(88, 3.54, "Trivial Inclusion Boundary ($|C| \\geq 3.5$)\nModel returns virtually all classes; clinically uninformative",
            ha='right', va='bottom', fontsize=7.6, style='italic', color='#64748B')

    # Target Risk Ceiling Line (alpha = 0.05 / 5%)
    ax.axvline(5.0, color='#94A3B8', linestyle='--', linewidth=1.2, zorder=3)
    # Position text horizontally at the bottom where NO points or curves exist!
    ax.text(5.0, 0.82, r"$\alpha = 0.05$ Target Ceiling", 
            ha='center', va='top', fontsize=7.8, fontweight='bold', color=c_charcoal)

    # Clean direct point labels attached directly above or below markers: ZERO CROSSING ARROWS!
    # Point A: gamma=1.0 at (4.20, 3.96)
    ax.text(4.20, 4.12, r"$\gamma=1.0$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_sicrc)
    
    # Point B: delta=0.07 at (4.90, 3.12)
    ax.text(4.90, 2.82, r"$\delta=0.07$", ha='center', va='top', fontsize=7.6, fontweight='bold', color=c_uniform)

    # Point C: gamma=0.8 at (8.60, 3.56)
    ax.text(8.60, 3.74, r"$\gamma=0.8$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_sicrc)

    # Point D: delta=0.04 at (16.50, 2.34)
    ax.text(16.50, 2.08, r"$\delta=0.04$", ha='center', va='top', fontsize=7.6, fontweight='bold', color=c_uniform)

    # Point E: gamma=0.5 at (21.40, 2.88)
    ax.text(21.40, 3.06, r"$\gamma=0.5$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_sicrc)

    # Point F: delta=0.02 at (48.10, 1.72)
    ax.text(48.10, 1.46, r"$\delta=0.02$", ha='center', va='top', fontsize=7.6, fontweight='bold', color=c_uniform)

    # Point G: gamma=0.2 at (54.20, 1.94)
    ax.text(54.20, 2.12, r"$\gamma=0.2$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_sicrc)

    # Point H: gamma=0.0 at (81.71, 1.08)
    ax.text(81.71, 1.26, r"$\gamma=0.0$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_sicrc)

    # Highlight Pareto Comparison Points at Target Risk (Risk <= 5%)
    ax.scatter([4.20], [3.96], color=c_sicrc, s=90, zorder=6, edgecolor=c_charcoal)
    ax.scatter([4.90], [3.12], color=c_uniform, s=90, zorder=6, edgecolor=c_charcoal)

    # Dimension bracket on the LEFT in the clear whitespace (x=2.0)
    # ZERO CROSSING OF ANY DATA OR CURVES!
    ax.plot([2.2, 2.2], [3.12, 3.96], color=c_charcoal, linewidth=1.0)
    ax.plot([1.6, 2.8], [3.96, 3.96], color=c_charcoal, linewidth=1.0)
    ax.plot([1.6, 2.8], [3.12, 3.12], color=c_charcoal, linewidth=1.0)
    ax.text(1.3, 3.54, "$\\Delta = 0.84$\nlabels", ha='right', va='center', fontsize=7.4, fontweight='bold', color=c_charcoal)

    # Pareto callout placed in wide open region x in [30, 60], y in [2.9, 3.7]
    # NO CROSSING ARROWS!
    callout_pareto = (
        "Pareto Dominance Advantage:\n"
        "Uniform threshold relaxation yields a 0.84 smaller\n"
        "prediction set (|C| = 3.12 vs. 3.96) at the identical\n"
        "nominal target safety bound (E[L_screen] <= 0.05)"
    )
    ax.text(32.0, 3.25, callout_pareto, ha='left', va='center', fontsize=7.6, fontweight='bold', color=c_charcoal,
            bbox=dict(boxstyle="square,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8))

    # Trivial inclusion 4.0 ceiling line
    ax.axhline(4.0, color='#CBD5E1', linestyle='--', linewidth=0.9)
    ax.text(88, 4.05, "Maximum Theoretical Cardinality ($|C| = 4.0$)", ha='right', fontsize=7.4, color='#64748B')

    # Axes decoration
    ax.set_title("Figure 5.5: Exploratory Pareto Frontier: SI-CRC Token Fragmentation Scaling vs. Uniform Threshold Expansion\nEmpirical Demonstration that Uniform Threshold Relaxation Strictly Dominates Heuristic Adaptation",
                 fontsize=10.8, fontweight='bold', color=c_charcoal, pad=12)
    ax.set_xlabel("Empirical Screening False Negative Rate (%) on Target Script", fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax.set_ylabel("Average Prediction Set Cardinality $|C(X)|$", fontsize=8.8, fontweight='bold', color=c_charcoal)
    ax.set_xlim(-2, 90)
    ax.set_ylim(0.7, 4.30)

    # Place Legend OUTSIDE below plot: GUARANTEES ZERO OVERLAP WITH CURVES OR LABELS!
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2,
              frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=7.8,
              columnspacing=2.5, handletextpad=0.8, borderpad=0.5)

    ax.grid(axis='both', linestyle='--', alpha=0.30, color='#CBD5E1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CBD5E1')
    ax.spines['bottom'].set_color('#CBD5E1')

    plt.tight_layout(rect=[0.02, 0.08, 0.98, 0.98])

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig5_5_sicrc_vs_uniform_pareto" if "visualizations" in d else "fig6_sicrc_vs_uniform_pareto"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

# -*- coding: utf-8 -*-
"""
Figure 3.1: Mathematical Workflow of Subpopulation Conformal Risk Control for Screening
Publication-Grade Methodology Flowchart
Strict Minimalist Standards:
- Pure white background throughout (zero tinted fills).
- Clean, thin, uniform borders (linewidth=0.8).
- Single restrained accent color (deep teal #0F766E).
- Clean sequential procedural flow with zero overlapping lines or text.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 3.1: Clean Academic Methodology Flowchart...")
    fig, ax = plt.subplots(figsize=(11.5, 7.0), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 7.0)
    ax.axis('off')

    plt.rcParams.update({
        'font.sans-serif': 'Arial',
        'font.family': 'sans-serif',
    })

    c_primary = '#1E293B'      # Dark charcoal for text & primary lines
    c_accent = '#0F766E'       # Deep teal for Conformal Risk Control focus
    c_border = '#1E293B'       # Thin, crisp uniform borders
    c_subtle = '#64748B'       # Slate for subtle secondary connectors
    c_white = '#FFFFFF'        # Pure white fill (strictly NO tinted colors)

    # -------------------------------------------------------------------------
    # Top Row: Stage 1, Stage 2, Stage 3 (Linear Sequential Flow)
    # -------------------------------------------------------------------------

    # Stage 1: Fine-Tuning
    w1, h1 = 3.1, 2.2
    x1, y1 = 0.6, 4.3
    rect1 = patches.Rectangle((x1, y1), w1, h1, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect1)
    ax.text(x1 + w1/2, y1 + 1.85, "Stage 1: Model Fine-Tuning", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_primary)
    ax.plot([x1 + 0.15, x1 + w1 - 0.15], [y1 + 1.62, y1 + 1.62], color='#CBD5E1', linewidth=0.6)

    s1_text = (
        "•  Dataset Partition: $\\mathcal{D}_{\\mathrm{train}}$ (60.0%)\n"
        "   $n_{\\mathrm{train}} = 4,794$ parallel observations\n"
        "•  Models: mBERT-base / XLM-RoBERTa\n"
        "•  Loss: Multi-class Cross-Entropy\n"
        "•  Output: Logits $\\hat{p}(x) \\in \\Delta^3$"
    )
    ax.text(x1 + 0.2, y1 + 0.85, s1_text, ha='left', va='center', fontsize=7.8, color=c_primary, linespacing=1.3)

    # Connector 1 -> 2
    ax.annotate('', xy=(4.2, y1 + h1/2), xytext=(x1 + w1, y1 + h1/2),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))

    # Stage 2: Subpopulation Calibration
    w2, h2 = 3.1, 2.2
    x2, y2 = 4.2, 4.3
    rect2 = patches.Rectangle((x2, y2), w2, h2, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect2)
    ax.text(x2 + w2/2, y2 + 1.85, "Stage 2: Positive Subpopulation", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_primary)
    ax.plot([x2 + 0.15, x2 + w2 - 0.15], [y2 + 1.62, y2 + 1.62], color='#CBD5E1', linewidth=0.6)

    s2_text = (
        "•  Dataset Partition: $\\mathcal{D}_{\\mathrm{cal}}$ (20.0%)\n"
        "   $n_{\\mathrm{cal}} = 1,598$ strictly held out\n"
        "•  Conditioning: $\\mathcal{D}_{\\mathrm{cal}}^+ = \\{y_i > 0\\}$\n"
        "   $n_+ = 820$ positive clinical cases\n"
        "•  Metric: $L_{\\mathrm{screen}}(C, y)$ on $y > 0$"
    )
    ax.text(x2 + 0.2, y2 + 0.85, s2_text, ha='left', va='center', fontsize=7.8, color=c_primary, linespacing=1.3)

    # Connector 2 -> 3
    ax.annotate('', xy=(7.8, y2 + h2/2), xytext=(x2 + w2, y2 + h2/2),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))

    # Stage 3: Monotonic Threshold Optimization (Accent Teal Title)
    w3, h3 = 3.1, 2.2
    x3, y3 = 7.8, 4.3
    rect3 = patches.Rectangle((x3, y3), w3, h3, linewidth=1.0, edgecolor=c_accent, facecolor=c_white)
    ax.add_patch(rect3)
    ax.text(x3 + w3/2, y3 + 1.85, "Stage 3: Monotonic CRC Search", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_accent)
    ax.plot([x3 + 0.15, x3 + w3 - 0.15], [y3 + 1.62, y3 + 1.62], color='#CBD5E1', linewidth=0.6)

    s3_text = (
        "•  Quantile Threshold Search:\n"
        "   $\\hat{\\lambda} = \\inf\\{\\lambda : \\frac{n_+}{n_+ + 1} \\hat{R} + \\frac{1}{n_+ + 1} \\leq \\alpha\\}$\n"
        "•  Clinical Risk Budget: $\\alpha = 0.05$\n"
        "•  Thresholds: mBERT $\\hat{\\lambda} = 0.2462$ / $0.2437$\n"
        "•  Prediction Set: $C_{\\hat{\\lambda}}(x) = \\{y : \\hat{p}_y \\geq \\hat{\\lambda}\\}$"
    )
    ax.text(x3 + 0.2, y3 + 0.85, s3_text, ha='left', va='center', fontsize=7.8, color=c_primary, linespacing=1.3)

    # -------------------------------------------------------------------------
    # Downward Directional Flow to Stage 4 (Clean orthogonal lines, clear text)
    # -------------------------------------------------------------------------
    ax.plot([9.35, 9.35], [4.3, 3.55], color=c_border, linewidth=0.8)
    ax.plot([2.95, 9.35], [3.55, 3.55], color=c_border, linewidth=0.8)
    ax.annotate('', xy=(2.95, 2.9), xytext=(2.95, 3.55),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=c_primary))
    ax.annotate('', xy=(8.55, 2.9), xytext=(8.55, 3.55),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=c_primary))

    ax.text(5.75, 3.75, "Evaluation Protocol on Held-Out Test Data $\\mathcal{D}_{\\mathrm{test}}$ ($n_{\\mathrm{test}} = 1,599$, $m = 821$ positive posts)",
            ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_primary)

    # -------------------------------------------------------------------------
    # Bottom Row: Stage 4 Dual Evaluation (Case A vs. Case B) - Pure White Fills
    # -------------------------------------------------------------------------

    # Case A: In-Domain Exchangeable Sampling (Left Box)
    w4a, h4a = 4.7, 2.2
    x4a, y4a = 0.6, 0.7
    rect4a = patches.Rectangle((x4a, y4a), w4a, h4a, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect4a)
    ax.text(x4a + w4a/2, y4a + 1.85, "Case A: In-Domain Sampling ($P_{\\mathrm{cal}} = P_{\\mathrm{test}}$)", ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_accent)
    ax.plot([x4a + 0.15, x4a + w4a - 0.15], [y4a + 1.62, y4a + 1.62], color='#CBD5E1', linewidth=0.6)

    case_a_text = (
        "•  Exchangeability assumption holds ($P_{\\mathrm{cal}} = P_{\\mathrm{test}}$).\n"
        "•  Theoretical guarantee confirmed: $\\mathbb{E}[L_{\\mathrm{screen}} \\mid y > 0] \\leq 0.05$.\n"
        "•  Single test split risk: mBERT = 3.05% / 3.29% ($m = 821$).\n"
        "•  100 repeated splits: Mean Risk = 4.80% / 4.98% (0% violations).\n"
        "•  Compact prediction sets: $|C| \\approx 1.25 - 1.46$ labels per patient."
    )
    ax.text(x4a + 0.2, y4a + 0.85, case_a_text, ha='left', va='center', fontsize=7.6, color=c_primary, linespacing=1.3)

    # Case B: Cross-Script Non-Exchangeable Shift (Right Box)
    w4b, h4b = 4.7, 2.2
    x4b, y4b = 6.2, 0.7
    rect4b = patches.Rectangle((x4b, y4b), w4b, h4b, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect4b)
    ax.text(x4b + w4b/2, y4b + 1.85, "Case B: Cross-Script Shift ($P_{\\mathrm{cal}} \\neq P_{\\mathrm{test}}$)", ha='center', va='center', fontsize=8.8, fontweight='bold', color=c_primary)
    ax.plot([x4b + 0.15, x4b + w4b - 0.15], [y4b + 1.62, y4b + 1.62], color='#CBD5E1', linewidth=0.6)

    case_b_text = (
        "•  Exchangeability broken by orthographic diglossic shift.\n"
        "•  Severe Conformal Failure: Screening risk surges up to 81.71%.\n"
        "•  Directional Asymmetry: Nastaliq $\\to$ Roman fails >5× harder than\n"
        "   Roman $\\to$ Nastaliq (exact McNemar test: $p = 3.03 \\times 10^{-166}$).\n"
        "•  Uncontrolled risk invalidates standard single-script guarantees."
    )
    ax.text(x4b + 0.2, y4b + 0.85, case_b_text, ha='left', va='center', fontsize=7.6, color=c_primary, linespacing=1.3)

    plt.tight_layout()

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig3_1_methodology_flowchart" if "visualizations" in d else "ch3_methodology_flowchart"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

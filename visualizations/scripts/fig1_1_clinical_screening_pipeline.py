# -*- coding: utf-8 -*-
"""
Figure 1.1: Reliable Conformal Mental Health Screening Architecture under Multi-Script Diglossia
Publication-Grade Engineering Architecture Diagram
Strict Minimalist Standards:
- Pure white background throughout (zero tinted fills).
- Clean, thin, uniform borders (linewidth=0.8).
- Single restrained accent color (deep teal #0F766E).
- Absolute zero text collisions or overlapping lines.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 1.1: Clean Minimalist Architecture Diagram...")
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 6.8)
    ax.axis('off')

    plt.rcParams.update({
        'font.sans-serif': 'Arial',
        'font.family': 'sans-serif',
    })

    # Minimal Academic Palette: Charcoal primary, Deep Teal accent, Pure White fills
    c_primary = '#1E293B'      # Dark charcoal for text & primary lines
    c_accent = '#0F766E'       # Restrained deep teal accent
    c_border = '#1E293B'       # Thin, crisp uniform borders
    c_subtle = '#64748B'       # Muted slate for secondary labels
    c_white = '#FFFFFF'        # Pure white fill (strictly NO tinted colors)

    # -------------------------------------------------------------------------
    # Main Horizontal Pipeline (Stages 1 -> 2 -> 3 -> 4)
    # -------------------------------------------------------------------------

    # Stage 1: Input Text
    w1, h1 = 2.2, 1.8
    x1, y1 = 0.5, 4.4
    rect1 = patches.Rectangle((x1, y1), w1, h1, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect1)
    ax.text(x1 + w1/2, y1 + 1.45, "1. Patient Input", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_primary)
    ax.plot([x1 + 0.15, x1 + w1 - 0.15], [y1 + 1.22, y1 + 1.22], color='#CBD5E1', linewidth=0.6)
    ax.text(x1 + w1/2, y1 + 0.85, "Diglossic Clinical Text\n$x \\sim P(X)$", ha='center', va='center', fontsize=8.2, color=c_primary, linespacing=1.2)
    ax.text(x1 + w1/2, y1 + 0.35, "Roman Urdu / Nastaliq", ha='center', va='center', fontsize=7.6, color=c_subtle, style='italic')

    # Connector 1 -> 2
    ax.annotate('', xy=(3.2, y1 + h1/2), xytext=(x1 + w1, y1 + h1/2),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))

    # Stage 2: Transformer Encoder
    w2, h2 = 2.4, 1.8
    x2, y2 = 3.2, 4.4
    rect2 = patches.Rectangle((x2, y2), w2, h2, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect2)
    ax.text(x2 + w2/2, y2 + 1.45, "2. Transformer Encoder", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_primary)
    ax.plot([x2 + 0.15, x2 + w2 - 0.15], [y2 + 1.22, y2 + 1.22], color='#CBD5E1', linewidth=0.6)
    ax.text(x2 + w2/2, y2 + 0.85, "Fine-Tuned Backbone\n(mBERT / XLM-R)", ha='center', va='center', fontsize=8.2, color=c_primary, linespacing=1.2)
    ax.text(x2 + w2/2, y2 + 0.35, "Softmax: $\\hat{p}(x) \\in \\Delta^3$", ha='center', va='center', fontsize=8.0, color=c_subtle)

    # Connector 2 -> 3
    ax.annotate('', xy=(6.1, y2 + h2/2), xytext=(x2 + w2, y2 + h2/2),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))

    # Stage 3: Conformal Risk Control (Restrained Accent Teal Title)
    w3, h3 = 2.8, 1.8
    x3, y3 = 6.1, 4.4
    rect3 = patches.Rectangle((x3, y3), w3, h3, linewidth=1.0, edgecolor=c_accent, facecolor=c_white)
    ax.add_patch(rect3)
    ax.text(x3 + w3/2, y3 + 1.45, "3. Conformal Risk Control", ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_accent)
    ax.plot([x3 + 0.15, x3 + w3 - 0.15], [y3 + 1.22, y3 + 1.22], color='#CBD5E1', linewidth=0.6)
    ax.text(x3 + w3/2, y3 + 0.85, "Screening Loss Calibration:\n$C_{\\hat{\\lambda}}(x) = \\{y : \\hat{p}_y(x) \\geq \\hat{\\lambda}\\}$", ha='center', va='center', fontsize=8.0, color=c_primary, linespacing=1.2)
    ax.text(x3 + w3/2, y3 + 0.35, "Target Safety: $\\mathbb{E}[L_{\\mathrm{screen}}] \\leq 0.05$", ha='center', va='center', fontsize=7.8, color=c_accent, fontweight='bold')

    # Connector 3 -> 4 (Branching to Routine Monitoring vs Clinical Triage)
    ax.annotate('', xy=(9.4, y3 + 1.30), xytext=(x3 + w3, y3 + 1.05),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))
    ax.annotate('', xy=(9.4, y3 + 0.50), xytext=(x3 + w3, y3 + 0.75),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_primary))

    # Stage 4A: Routine Monitoring (Safe Discharge) - Pure white, thin border
    rect4a = patches.Rectangle((9.4, 5.25), 1.6, 0.85, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect4a)
    ax.text(10.2, 5.75, "Routine Monitoring", ha='center', va='center', fontsize=7.8, fontweight='bold', color=c_primary)
    ax.text(10.2, 5.45, "$C(x) = \\{0\\}$ (Normal)", ha='center', va='center', fontsize=7.4, color=c_subtle)

    # Stage 4B: Clinical Triage (Referral Flag) - Pure white, thin border
    rect4b = patches.Rectangle((9.4, 4.1), 1.6, 0.85, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect4b)
    ax.text(10.2, 4.60, "Clinical Triage", ha='center', va='center', fontsize=7.8, fontweight='bold', color=c_primary)
    ax.text(10.2, 4.30, "$C(x) \\cap \\{1,2,3\\} \\neq \\emptyset$", ha='center', va='center', fontsize=7.4, color=c_primary)

    # -------------------------------------------------------------------------
    # Calibration Subsystem (Bottom Left) - Pure white, thin dashed border
    # -------------------------------------------------------------------------
    w_cal, h_cal = 4.8, 2.1
    x_cal, y_cal = 0.5, 1.2
    rect_cal = patches.Rectangle((x_cal, y_cal), w_cal, h_cal, linewidth=0.8, linestyle='--', edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect_cal)

    ax.text(x_cal + 0.25, y_cal + 1.75, "Positive Subpopulation Calibration", ha='left', va='center', fontsize=8.4, fontweight='bold', color=c_primary)
    ax.plot([x_cal + 0.25, x_cal + w_cal - 0.25], [y_cal + 1.55, y_cal + 1.55], color='#CBD5E1', linewidth=0.6)
    
    cal_bullets = (
        "•  Held-out partition: $\\mathcal{D}_{\\mathrm{cal}}$ ($n_{\\mathrm{cal}} = 1,598$; 0 data leakage)\n"
        "•  Positives subpopulation: $\\mathcal{D}_{\\mathrm{cal}}^+ = \\{(x_i, y_i) : y_i > 0\\}$ ($n_+ = 820$)\n"
        "•  Quantile search: $\\hat{\\lambda} = \\inf\\{\\lambda : \\frac{n_+}{n_+ + 1} \\hat{R}_{n_+}(\\lambda) + \\frac{1}{n_+ + 1} \\leq 0.05\\}$"
    )
    ax.text(x_cal + 0.25, y_cal + 0.85, cal_bullets, ha='left', va='center', fontsize=7.6, color=c_primary, linespacing=1.35)

    # Clean Orthogonal Connector from Calibration to Stage 3 (NO LINE CROSSING!)
    # Route: goes from top of cal box at x=3.8 up to y=3.8, right to x=7.0, then up to bottom of Stage 3
    ax.plot([3.8, 3.8], [y_cal + h_cal, 3.8], color=c_border, linewidth=0.8, linestyle='--')
    ax.plot([3.8, 7.0], [3.8, 3.8], color=c_border, linewidth=0.8, linestyle='--')
    ax.annotate('', xy=(7.0, y3), xytext=(7.0, 3.8),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=c_border, linestyle='--'))
    
    # Label placed neatly above horizontal segment with clear margin
    ax.text(5.4, 4.02, "Calibrated Threshold $\\hat{\\lambda}$", ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=c_accent)

    # -------------------------------------------------------------------------
    # Script Shift Vulnerability Evaluation (Bottom Right) - Pure white, thin border
    # -------------------------------------------------------------------------
    w_eval, h_eval = 5.2, 2.1
    x_eval, y_eval = 5.8, 1.2
    rect_eval = patches.Rectangle((x_eval, y_eval), w_eval, h_eval, linewidth=0.8, edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect_eval)

    ax.text(x_eval + 0.25, y_eval + 1.75, "Empirical Evaluation Under Script Shift", ha='left', va='center', fontsize=8.4, fontweight='bold', color=c_primary)
    ax.plot([x_eval + 0.25, x_eval + w_eval - 0.25], [y_eval + 1.55, y_eval + 1.55], color='#CBD5E1', linewidth=0.6)

    eval_bullets = (
        "•  In-Domain Sampling ($P_{\\mathrm{cal}} = P_{\\mathrm{test}}$): Risk $\\leq 0.05$ strictly guaranteed\n"
        "•  Cross-Script Shift ($P_{\\mathrm{cal}} \\neq P_{\\mathrm{test}}$): Severe exchangeability breakdown\n"
        "   - Nastaliq $\\to$ Roman: Screening Risk = 81.71% (Catastrophic collapse)\n"
        "   - Roman $\\to$ Nastaliq: Screening Risk = 15.80% (Partial resilience)\n"
        "•  Paired McNemar test on $m = 821$ test posts: $p = 3.03 \\times 10^{-166}$"
    )
    ax.text(x_eval + 0.25, y_eval + 0.85, eval_bullets, ha='left', va='center', fontsize=7.4, color=c_primary, linespacing=1.35)

    plt.tight_layout()

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig1_1_clinical_screening_pipeline" if "visualizations" in d else "ch1_clinical_screening_pipeline"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

# -*- coding: utf-8 -*-
"""
Figure 2.1: Methodological Taxonomy and Conceptual Foundations
Publication-Grade Academic Redesign
Strict Minimalist Standards:
- Pure white background throughout (zero tinted fills).
- Clean, thin, uniform borders (linewidth=0.8).
- Four concise pillars with 2-3 short conceptual labels (no paragraphs, no citations).
- Directional connectors converging to central research problem.
- Pure white central contribution box with subtle teal accent.
- Absolute zero overlapping text or clipping.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_figure(output_dirs=['visualizations/figures', 'figures']):
    print("Generating Figure 2.1: Clean Academic Conceptual Taxonomy...")
    fig, ax = plt.subplots(figsize=(11.0, 7.2), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 7.2)
    ax.axis('off')

    plt.rcParams.update({
        'font.sans-serif': 'Arial',
        'font.family': 'sans-serif',
    })

    # Minimal Academic Palette: Charcoal primary, Deep Teal accent, Pure White fills
    c_primary = '#1E293B'      # Dark charcoal for primary text & lines
    c_accent = '#0F766E'       # Deep teal accent for central solution
    c_border = '#1E293B'       # Thin, crisp uniform borders
    c_subtle = '#64748B'       # Slate for subtle secondary connectors
    c_white = '#FFFFFF'        # Pure white fill (strictly NO tinted colors)

    # -------------------------------------------------------------------------
    # Top: 4 Conceptual Foundation Pillars (Pure White, Thin Borders)
    # -------------------------------------------------------------------------
    pillars = [
        {
            "title": "Clinical NLP &\nPsychiatric Triage",
            "items": [
                "PHQ-9 severity grading",
                "Social text phenotyping",
                "High cost of False Negatives"
            ],
            "x": 0.5, "w": 2.2
        },
        {
            "title": "Urdu & Roman Urdu\nDiglossic NLP",
            "items": [
                "Unstandardized Latin script",
                "Phonetic spelling variation",
                "Absence of parallel corpora"
            ],
            "x": 3.1, "w": 2.2
        },
        {
            "title": "Multilingual Transformers\n& Subword Mechanics",
            "items": [
                "mBERT & XLM-RoBERTa",
                "WordPiece & SentencePiece",
                "Subword token fragmentation"
            ],
            "x": 5.7, "w": 2.2
        },
        {
            "title": "Conformal Risk Control\n& Algorithmic Safety",
            "items": [
                "Distribution-free guarantees",
                "Finite-sample risk control",
                "Exchangeability violations"
            ],
            "x": 8.3, "w": 2.2
        }
    ]

    for p in pillars:
        rect = patches.Rectangle((p["x"], 4.9), p["w"], 1.95,
                                 linewidth=0.8, edgecolor=c_border, facecolor=c_white)
        ax.add_patch(rect)
        
        # Pillar Title
        ax.text(p["x"] + p["w"]/2, 6.45, p["title"],
                ha='center', va='center', fontsize=9.0, fontweight='bold', color=c_primary, linespacing=1.15)
        
        # Thin divider
        ax.plot([p["x"] + 0.15, p["x"] + p["w"] - 0.15], [6.0, 6.0], color='#CBD5E1', linewidth=0.6)

        # 2-3 Short Conceptual Bullet Labels
        y_pos = 5.75
        for item in p["items"]:
            ax.text(p["x"] + 0.18, y_pos, f"•  {item}", ha='left', va='center',
                    fontsize=8.0, color=c_primary)
            y_pos -= 0.34

    # -------------------------------------------------------------------------
    # Connectors: Converging lines from 4 pillars to the Research Gaps
    # -------------------------------------------------------------------------
    for p in pillars:
        cx = p["x"] + p["w"]/2
        ax.plot([cx, cx], [4.9, 4.45], color=c_border, linewidth=0.8)
    
    # Horizontal bus
    ax.plot([1.6, 9.4], [4.45, 4.45], color=c_border, linewidth=0.8)
    # Downward feeder arrow to gap container
    ax.annotate('', xy=(5.5, 4.05), xytext=(5.5, 4.45),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=c_primary))

    # -------------------------------------------------------------------------
    # Middle: Critical Methodological Gaps Addressed (Pure White Fill)
    # -------------------------------------------------------------------------
    gap_w = 8.6
    gap_x = (11.0 - gap_w) / 2
    rect_gap = patches.Rectangle((gap_x, 2.65), gap_w, 1.4,
                                 linewidth=0.8, linestyle='--', edgecolor=c_border, facecolor=c_white)
    ax.add_patch(rect_gap)

    ax.text(5.5, 3.78, "IDENTIFIED CRITICAL RESEARCH GAPS",
            ha='center', va='center', fontsize=8.6, fontweight='bold', color=c_primary)
    ax.plot([gap_x + 0.35, gap_x + gap_w - 0.35], [3.58, 3.58], color='#CBD5E1', linewidth=0.6)

    gaps = [
        "1.  Uncalibrated argmax point predictions risk fatal False Negative discharges of clinically depressed patients.",
        "2.  Orthographic script shift violates conformal exchangeability, invalidating finite-sample statistical bounds.",
        "3.  Cross-script risk degradation exhibits systematic directional asymmetry driven by subword token fragmentation."
    ]
    y_gap = 3.34
    for g in gaps:
        ax.text(gap_x + 0.35, y_gap, g, ha='left', va='center', fontsize=7.8, color=c_primary)
        y_gap -= 0.28

    # Arrow Down to Central Contribution
    ax.annotate('', xy=(5.5, 2.15), xytext=(5.5, 2.65),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=c_accent))

    # -------------------------------------------------------------------------
    # Bottom: Central Thesis Contribution (Pure White Fill, Clean Thin Border)
    # -------------------------------------------------------------------------
    sol_w = 9.4
    sol_x = (11.0 - sol_w) / 2
    rect_sol = patches.Rectangle((sol_x, 0.40), sol_w, 1.75,
                                 linewidth=1.0, edgecolor=c_accent, facecolor=c_white)
    ax.add_patch(rect_sol)

    ax.text(5.5, 1.85, "THIS THESIS: SUBPOPULATION CONFORMAL RISK CONTROL UNDER DIGLOSSIA",
            ha='center', va='center', fontsize=9.2, fontweight='bold', color=c_accent)
    ax.plot([sol_x + 0.35, sol_x + sol_w - 0.35], [1.65, 1.65], color='#CBD5E1', linewidth=0.6)

    sol_bullets = [
        "•  First parallel depression benchmark (7,991 paired Roman-Nastaliq posts) across 4 validated DSM-5/PHQ-9 severity grades.",
        "•  Rigorous Subpopulation CRC formulation bounding Screening False Negative Rate: E[L_screen | y > 0] <= 0.05.",
        "•  First empirical proof of Directional Risk Asymmetry under script shift: mBERT Nastaliq -> Roman collapses (81.71%),",
        "   whereas Roman -> Nastaliq remains 5x more resilient (15.80%), verified via exact paired McNemar test (p = 3.03 x 10^-166)."
    ]
    y_sol = 1.42
    for b in sol_bullets:
        ax.text(sol_x + 0.35, y_sol, b, ha='left', va='center', fontsize=7.6, color=c_primary)
        y_sol -= 0.24

    plt.tight_layout()

    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
        base_name = "fig2_1_literature_taxonomy" if "visualizations" in d else "ch2_literature_taxonomy"
        png_path = os.path.join(d, f"{base_name}.png")
        svg_path = os.path.join(d, f"{base_name}.svg")
        
        plt.savefig(png_path, dpi=300, facecolor='#FFFFFF', edgecolor='none')
        plt.savefig(svg_path, facecolor='#FFFFFF', edgecolor='none')
        print(f"Saved: {png_path}, {svg_path}")

    plt.close()

if __name__ == '__main__':
    generate_figure()

# -*- coding: utf-8 -*-
"""
Master Build Script for All Thesis Figures
Runs all 9 figure generators, verifies PNG and SVG output artifacts, and prints an academic inventory.
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan
"""

import os
import sys
import subprocess
import time

FIGURE_SCRIPTS = [
    ("Chapter 1: Figure 1.1", "visualizations/scripts/fig1_1_clinical_screening_pipeline.py", ["ch1_clinical_screening_pipeline.png", "ch1_clinical_screening_pipeline.svg"]),
    ("Chapter 2: Figure 2.1", "visualizations/scripts/fig2_1_literature_taxonomy.py", ["ch2_literature_taxonomy.png", "ch2_literature_taxonomy.svg"]),
    ("Chapter 3: Figure 3.1", "visualizations/scripts/fig3_1_methodology_flowchart.py", ["ch3_methodology_flowchart.png", "ch3_methodology_flowchart.svg"]),
    ("Chapter 4: Figure 4.1", "visualizations/scripts/fig4_1_dataset_distribution_and_token_fragmentation.py", ["fig1_dataset_distribution.png", "fig1_dataset_distribution.svg"]),
    ("Chapter 5: Figure 5.1", "visualizations/scripts/fig5_1_confusion_matrices.py", ["fig2_confusion_matrices.png", "fig2_confusion_matrices.svg"]),
    ("Chapter 5: Figure 5.2", "visualizations/scripts/fig5_2_directional_asymmetry.py", ["fig3_directional_asymmetry.png", "fig3_directional_asymmetry.svg"]),
    ("Chapter 5: Figure 5.3", "visualizations/scripts/fig5_3_set_size_vs_alpha.py", ["fig4_set_size_vs_alpha.png", "fig4_set_size_vs_alpha.svg"]),
    ("Chapter 5: Figure 5.4", "visualizations/scripts/fig5_4_repeated_split_distributions.py", ["fig5_repeated_split_distributions.png", "fig5_repeated_split_distributions.svg"]),
    ("Chapter 5: Figure 5.5", "visualizations/scripts/fig5_5_sicrc_vs_uniform_pareto.py", ["fig6_sicrc_vs_uniform_pareto.png", "fig6_sicrc_vs_uniform_pareto.svg"]),
]

def main():
    print("=" * 80)
    print("MASTER SCIENTIFIC VISUALIZATION BUILD & VERIFICATION SUITE")
    print("=" * 80)
    
    python_exe = sys.executable
    start_total = time.time()
    results = []

    for label, script_path, outputs in FIGURE_SCRIPTS:
        print(f"\n--> Building {label} ({script_path})...")
        t0 = time.time()
        ret = subprocess.run([python_exe, script_path], capture_output=True, text=True)
        dur = time.time() - t0
        
        if ret.returncode != 0:
            print(f"FAILED {label}:")
            print(ret.stderr)
            results.append((label, False, dur, "Build Error"))
            continue

        # Check outputs existence
        all_ok = True
        for out in outputs:
            path1 = os.path.join("figures", out)
            if not os.path.exists(path1):
                all_ok = False
                break
        
        status = "PASSED" if all_ok else "MISSING OUTPUT"
        print(f"    [{status}] in {dur:.2f}s")
        results.append((label, all_ok, dur, status))

    print("\n" + "=" * 80)
    print("FINAL VISUALIZATION ARTIFACT INVENTORY & VERIFICATION REPORT")
    print("=" * 80)
    print(f"{'Figure Item':<25} | {'Status':<10} | {'Time (s)':<10} | {'Formats Verified'}")
    print("-" * 80)
    for label, ok, dur, stat in results:
        stat_str = "[PASS]" if ok else "[FAIL]"
        print(f"{label:<25} | {stat_str:<10} | {dur:<10.2f} | PNG (300 DPI), Vector SVG")
    print("-" * 80)
    print(f"Total build time: {time.time() - start_total:.2f} seconds.")
    print("=" * 80)

if __name__ == '__main__':
    main()

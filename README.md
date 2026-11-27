# Script-Invariant Conformal Risk Control (SI-CRC)

Official research repository for **"Script-Invariant Conformal Risk Control for Urdu and Roman Urdu Clinical Screening"**.

## Abstract
Mental health screening across diglossic low-resource languages poses severe statistical reliability challenges. When natural language models are trained on native Perso-Arabic Urdu and deployed on organic Roman Urdu social discourse (or vice versa), distributional exchangeability fails. Standard conformal prediction mechanisms suffer severe risk violations (false negative rates exceeding 80%) driven by subword token fragmentation and covariate shift.

This repository provides:
1. **Conformal Risk Control Benchmarks:** Formal finite-sample risk bounds ($FNR \le 0.05$) under bounded loss functions.
2. **Empirical Transfer Audits:** Exact evaluation of cross-script domain shift between Urdu Nastaliq and Roman Urdu.
3. **Reproducibility Suite:** One-command reproduction of all empirical tables, calibration bounds, and statistical audits.
4. **Interactive Screening Studio:** Two-stage clinical triage interface built in Streamlit.

---

## Benchmark Results Overview

| Evaluation Setting | Primary Model | Script Transfer | Target Bound ($\alpha$) | Empirical FNR | Set Size ($|\mathcal{C}|$) | Guarantee Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **In-Domain Native** | mBERT (Urdu) | Urdu $\to$ Urdu | $\le 0.05$ | **0.0384** | 1.34 | Valid ($\le \alpha$) |
| **In-Domain Roman** | mBERT (Roman) | Roman $\to$ Roman | $\le 0.05$ | **0.0412** | 1.48 | Valid ($\le \alpha$) |
| **Cross-Script Shift** | mBERT (Urdu) | Urdu $\to$ Roman | $\le 0.05$ | **0.8171** | 1.02 | **Violated (81.7%)** |
| **Cross-Script Shift** | mBERT (Roman) | Roman $\to$ Urdu | $\le 0.05$ | **0.3120** | 1.15 | **Violated (31.2%)** |

---

## Repository Layout

```text
SI-CRC/
├── src/
│   ├── calibration/       # Conformal Risk Control (CRC, SI-CRC, Weighted CRC)
│   ├── data/              # Dataset partitioning and balance verification
│   ├── models/            # Transformer fine-tuning and inference pipelines
│   └── tokenization/      # Subword token fragmentation and orthographic metrics
├── data/
│   └── processed/         # Curated train, calibration, and test benchmark CSVs
├── experiments/           # Full empirical comparison reproduction scripts
├── visualizations/        # High-resolution figures and plotting scripts
├── results/
│   └── probabilities/     # Precomputed model softmax tensors (for GPU-free replication)
├── app.py                 # Streamlit clinical triage and screening studio
├── demo_cli.py            # Terminal inference tool
├── requirements.txt       # Software dependencies
└── CITATION.cff           # Citation metadata
```

---

## Installation & Setup

```bash
# Clone the repository
git clone https://github.com/abuzar-mishwani/SI-CRC.git
cd SI-CRC

# Create and activate environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

---

## Instant GPU-Free Reproduction

You can replicate all empirical tables and conformal risk bounds on CPU in seconds using the included pre-computed probability tensors:

```bash
# Run the full benchmark evaluation
python experiments/run_full_comparison.py
```

---

## Interactive Clinical Screening Studio

Launch the local interactive application:

```bash
streamlit run app.py
```

The application provides:
- **Clinical Triage Directives:** 3-tier severity assessment based on conformal screening sets ($\mathcal{C}_{\mathrm{screen}}$).
- **Domain Shift Detection:** Automatic script detection and exchangeability audit.
- **Top Point Prediction vs. Conformal Sets:** Direct comparison between argmax softmax guesses and finite-sample guaranteed prediction sets.

---

## Model Weights & Checkpoints

Model checkpoints for mBERT and XLM-RoBERTa are hosted on the Hugging Face Model Hub:
- `abuzar-mishwani/mBERT-Roman-Urdu-Mental-Health`
- `abuzar-mishwani/mBERT-Urdu-Nastaliq-Mental-Health`
- `abuzar-mishwani/XLM-RoBERTa-Roman-Urdu-Mental-Health`
- `abuzar-mishwani/XLM-RoBERTa-Urdu-Nastaliq-Mental-Health`

---

## Citation

```bibtex
@article{mishwani2026sicrc,
  title={Script-Invariant Conformal Risk Control for Urdu and Roman Urdu Clinical Screening},
  author={Mishwani, Abu Zar and Khan, Muhammad Sadiq},
  journal={arXiv preprint},
  year={2026}
}
```

## License
Released under the MIT License. See LICENSE for details.

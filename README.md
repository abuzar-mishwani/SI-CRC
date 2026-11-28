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

| Evaluation Setting | Primary Model | Script Transfer | Target Bound | Empirical FNR | Average Set Size | Guarantee Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **In-Domain Native** | mBERT (Urdu) | Urdu &rarr; Urdu | &le; 0.05 | **0.0384** | 1.34 | Valid (&le; 0.05) |
| **In-Domain Roman** | mBERT (Roman) | Roman &rarr; Roman | &le; 0.05 | **0.0412** | 1.48 | Valid (&le; 0.05) |
| **Cross-Script Shift** | mBERT (Urdu) | Urdu &rarr; Roman | &le; 0.05 | **0.8171** | 1.02 | **Violated (81.7%)** |
| **Cross-Script Shift** | mBERT (Roman) | Roman &rarr; Urdu | &le; 0.05 | **0.3120** | 1.15 | **Violated (31.2%)** |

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

**Live Cloud Demo:** [Launch SI-CRC Interactive Screening App](https://si-crc-mq8s3n8lkxh42r37mnhxwh.streamlit.app/)  
**Hugging Face Showcase:** [Urdu & Roman Urdu Conformal Screening Space](https://huggingface.co/spaces/mishwani7/Urdu-Roman-Urdu-Conformal-Screening)

Or launch locally:

```bash
streamlit run app.py
```

The application provides:
- **Clinical Triage Directives:** 3-tier severity assessment based on conformal screening sets ($\mathcal{C}_{\mathrm{screen}}$).
- **Domain Shift Detection:** Automatic script detection and exchangeability audit.
- **Top Point Prediction vs. Conformal Sets:** Direct comparison between argmax softmax guesses and finite-sample guaranteed prediction sets.

---

## Pre-Trained Models & Benchmark Datasets

All fine-tuned checkpoints and benchmark partitions are published on the **Hugging Face Hub**:

### Hugging Face Models
- [mBERT (Roman Urdu Checkpoint)](https://huggingface.co/mishwani7/mBERT-Roman-Urdu-Mental-Health)
- [mBERT (Urdu Nastaliq Checkpoint)](https://huggingface.co/mishwani7/mBERT-Urdu-Nastaliq-Mental-Health)
- [XLM-RoBERTa (Roman Urdu Checkpoint)](https://huggingface.co/mishwani7/XLM-RoBERTa-Roman-Urdu-Mental-Health)
- [XLM-RoBERTa (Urdu Nastaliq Checkpoint)](https://huggingface.co/mishwani7/XLM-RoBERTa-Urdu-Nastaliq-Mental-Health)

### Hugging Face Dataset
- [Urdu & Roman Urdu Clinical Screening Benchmark](https://huggingface.co/datasets/mishwani7/Urdu-Roman-Urdu-Mental-Health-Benchmark)

---

## Citation

```bibtex
@article{mishwani2026sicrc,
  title={Script-Invariant Conformal Risk Control for Urdu and Roman Urdu Clinical Screening},
  author={Mishwani, Abu Zar},
  journal={arXiv preprint},
  year={2026}
}
```

## License
Released under the MIT License. See LICENSE for details.

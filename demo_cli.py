"""
Interactive CLI Demo for Multilingual Mental Health Screening with Conformal Risk Control
Author: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)
Supervisor: Dr. Muhammad Sadiq Khan

Usage:
  Interactive Mode:
    python demo_cli.py

  Direct Text Mode:
    python demo_cli.py --text "aaj main bohot udaas aur bebas mehsus kar raha hoon" --model bert_roman
    python demo_cli.py --text "میں آج بہت اداس اور پریشان ہوں" --model xlm_urdu
"""

import os
import sys
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_MAP = {
    "bert_roman": {
        "name": "mBERT (Fine-tuned on Roman Urdu)",
        "path": "results/bert-base-multilingual-cased_roman",
        "lambda_exact": 0.9280,
        "lambda_screen": 0.7585,
    },
    "bert_urdu": {
        "name": "mBERT (Fine-tuned on Native Urdu)",
        "path": "results/bert-base-multilingual-cased_urdu",
        "lambda_exact": 0.9095,
        "lambda_screen": 0.7630,
    },
    "xlm_roman": {
        "name": "XLM-RoBERTa (Fine-tuned on Roman Urdu)",
        "path": "results/xlm-roberta-base_roman",
        "lambda_exact": 0.9105,
        "lambda_screen": 0.7330,
    },
    "xlm_urdu": {
        "name": "XLM-RoBERTa (Fine-tuned on Native Urdu)",
        "path": "results/xlm-roberta-base_urdu",
        "lambda_exact": 0.9255,
        "lambda_screen": 0.6960,
    },
}

LABELS = ["Non-Depression (0)", "Mild Depression (1)", "Moderate Depression (2)", "Severe Depression (3)"]
SHORT_LABELS = ["Non-Depression", "Mild", "Moderate", "Severe"]

def detect_script(text: str) -> str:
    # Check if Arabic/Urdu unicode characters exist (0600 - 06FF)
    urdu_chars = [c for c in text if '\u0600' <= c <= '\u06FF']
    if len(urdu_chars) > len(text) * 0.2:
        return "Native Urdu (Perso-Arabic script)"
    return "Roman Urdu (Latin script)"

def predict(text: str, model_key: str = "bert_roman"):
    info = MODEL_MAP[model_key]
    model_path = info["path"]
    lam_screen = info["lambda_screen"]
    lam_exact = info["lambda_exact"]

    print(f"\nLoading {info['name']} from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.eval()

    script = detect_script(text)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze().numpy()

    pred_class = int(np.argmax(probs))
    top_prob = float(probs[pred_class])

    # Conformal Prediction Sets
    # C_lambda = {y : prob_y >= 1 - lambda}
    thresh_screen = 1.0 - lam_screen
    thresh_exact = 1.0 - lam_exact

    set_screen = [SHORT_LABELS[i] for i, p in enumerate(probs) if p >= thresh_screen]
    set_exact = [SHORT_LABELS[i] for i, p in enumerate(probs) if p >= thresh_exact]

    # Clinical screening decision:
    # Is any positive depression label (mild, moderate, severe) in the screening set?
    has_positive = any(label in ["Mild", "Moderate", "Severe"] for label in set_screen)

    print("\n" + "=" * 65)
    print("           MENTAL HEALTH SCREENING & RISK CONTROL RESULT")
    print("=" * 65)
    print(f"Input Text:       \"{text}\"")
    print(f"Detected Script:  {script}")
    print(f"Model Employed:   {info['name']}")
    print("-" * 65)
    print("Softmax Probability Distribution:")
    for i, (label, p) in enumerate(zip(LABELS, probs)):
        bar = "█" * int(p * 30)
        print(f"  {label:<24}: {p*100:5.2f}% | {bar}")

    print("-" * 65)
    print(f"Point Prediction (Top-1):    {LABELS[pred_class]} (Confidence: {top_prob*100:.1f}%)")
    print(f"Conformal Screening Set:     {set_screen} (Threshold cutoff: {thresh_screen*100:.1f}%)")
    print(f"Exact Severity Grade Set:    {set_exact} (Threshold cutoff: {thresh_exact*100:.1f}%)")
    print("-" * 65)

    if has_positive:
        print(">> CLINICAL SCREENING DECISION: [FLAGGED FOR EVALUATION]")
        print("   Patient text shows positive indicators of depression.")
        print(f"   Candidate severity levels: {set_screen}")
    else:
        print(">> CLINICAL SCREENING DECISION: [NON-DEPRESSIVE / LOW RISK]")
        print("   Prediction set contains only non-depression. Low clinical priority.")
    print("=" * 65 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Interactive Screening CLI with Conformal Risk Control")
    parser.add_argument("--text", type=str, default="", help="Text to screen (in Roman Urdu or Native Urdu)")
    parser.add_argument("--model", type=str, default="bert_roman", choices=list(MODEL_MAP.keys()), help="Model to use")
    args = parser.parse_args()

    if args.text.strip():
        predict(args.text, args.model)
        return

    # Interactive Loop
    print("\n" + "=" * 65)
    print("  URDU & ROMAN URDU MENTAL HEALTH CONFORMAL SCREENING SYSTEM")
    print("  M.Phil. CS Research | University of Chitral | Abu Zar Mishwani")
    print("=" * 65)

    while True:
        print("\nAvailable Models:")
        for k, v in MODEL_MAP.items():
            print(f"  [{k}]: {v['name']}")

        model_choice = input("\nSelect model (default 'bert_roman', or 'q' to quit): ").strip()
        if model_choice.lower() == 'q':
            break
        if not model_choice:
            model_choice = "bert_roman"
        if model_choice not in MODEL_MAP:
            print("Invalid choice, defaulting to 'bert_roman'.")
            model_choice = "bert_roman"

        user_text = input("Enter Urdu or Roman Urdu statement to screen:\n> ").strip()
        if not user_text:
            print("No text entered, skipping...")
            continue

        predict(user_text, model_choice)

if __name__ == "__main__":
    main()


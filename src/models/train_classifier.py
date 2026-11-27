"""
Multilingual Transformer Training & Evaluation Pipeline
Models: mBERT (bert-base-multilingual-cased) and XLM-RoBERTa (xlm-roberta-base)
Supports training on Native Urdu or Roman Urdu, with in-script and cross-script evaluation.
Extracts calibrated softmax probability distributions required for Conformal Risk Control.
Includes CPU multi-core optimizations and optional layer freezing for rapid execution.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Optimize PyTorch CPU execution
if torch.cuda.is_available() is False:
    num_cpus = os.cpu_count() or 4
    torch.set_num_threads(num_cpus)
    print(f"Configured PyTorch CPU multi-threading with {num_cpus} threads.")

class TextClassificationDataset(Dataset):
    """
    High-performance pre-tokenized dataset.
    Tokenizes all texts in a single vectorized C++ pass on initialization,
    eliminating per-sample Python string overhead in the training loop.
    """
    def __init__(self, texts, labels, tokenizer, max_length=64):
        texts_clean = [str(t) for t in texts]
        enc = tokenizer(
            texts_clean,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt"
        )
        self.input_ids = enc['input_ids']
        self.attention_mask = enc['attention_mask']
        self.token_type_ids = enc.get('token_type_ids', None)
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels': self.labels[idx]
        }
        if self.token_type_ids is not None:
            item['token_type_ids'] = self.token_type_ids[idx]
        return item

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids.to(device))
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            
    all_probs = np.concatenate(all_probs, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "class_precision": [float(p) for p in precision],
        "class_recall": [float(r) for r in recall],
        "class_f1": [float(f) for f in f1],
        "confusion_matrix": cm
    }
    return metrics, all_probs

def train_and_evaluate(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing compute device: {device}")
    
    # 1. Load Data
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    train_path = os.path.join(base_dir, "data", "processed", "benchmark_train.csv")
    cal_path = os.path.join(base_dir, "data", "processed", "benchmark_calibration.csv")
    test_path = os.path.join(base_dir, "data", "processed", "benchmark_test.csv")
    
    df_train = pd.read_csv(train_path)
    df_cal = pd.read_csv(cal_path)
    df_test = pd.read_csv(test_path)
    
    print(f"Loaded: Train={len(df_train)}, Calibration={len(df_cal)}, Test={len(df_test)}")
    
    train_col = f"text_{args.train_script}"
    eval_in_col = f"text_{args.train_script}"
    eval_cross_col = "text_urdu" if args.train_script == "roman" else "text_roman"
    cross_script_name = "urdu" if args.train_script == "roman" else "roman"
    
    print(f"Training on script: {args.train_script.upper()} (column: '{train_col}')")
    print(f"Cross-script transfer target: {cross_script_name.upper()} (column: '{eval_cross_col}')")
    
    # 2. Tokenizer and Model
    print(f"\nInitializing Tokenizer and Model: {args.model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=4, local_files_only=True)
    
    # Optional Layer Freezing for CPU speedup & feature preservation
    if args.freeze_layers > 0:
        print(f"Freezing bottom {args.freeze_layers} transformer encoder layers for efficient training...")
        if hasattr(model, 'bert'):
            for i in range(min(args.freeze_layers, len(model.bert.encoder.layer))):
                for param in model.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
            for param in model.bert.embeddings.parameters():
                param.requires_grad = False
        elif hasattr(model, 'roberta'):
            for i in range(min(args.freeze_layers, len(model.roberta.encoder.layer))):
                for param in model.roberta.encoder.layer[i].parameters():
                    param.requires_grad = False
            for param in model.roberta.embeddings.parameters():
                param.requires_grad = False
                
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    model.to(device)
    
    # 3. Create Datasets and Loaders
    train_dataset = TextClassificationDataset(df_train[train_col], df_train['label_id'], tokenizer, args.max_length)
    cal_in_dataset = TextClassificationDataset(df_cal[eval_in_col], df_cal['label_id'], tokenizer, args.max_length)
    cal_cross_dataset = TextClassificationDataset(df_cal[eval_cross_col], df_cal['label_id'], tokenizer, args.max_length)
    test_in_dataset = TextClassificationDataset(df_test[eval_in_col], df_test['label_id'], tokenizer, args.max_length)
    test_cross_dataset = TextClassificationDataset(df_test[eval_cross_col], df_test['label_id'], tokenizer, args.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    cal_in_loader = DataLoader(cal_in_dataset, batch_size=args.batch_size*2, shuffle=False)
    cal_cross_loader = DataLoader(cal_cross_dataset, batch_size=args.batch_size*2, shuffle=False)
    test_in_loader = DataLoader(test_in_dataset, batch_size=args.batch_size*2, shuffle=False)
    test_cross_loader = DataLoader(test_cross_dataset, batch_size=args.batch_size*2, shuffle=False)
    
    # 4. Class-Weighted Loss
    classes = np.array([0, 1, 2, 3])
    class_weights = compute_class_weight('balanced', classes=classes, y=df_train['label_id'].values)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"Balanced class weights: {class_weights.round(3)}")
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    
    # 5. Optimizer and Scheduler
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    
    # 6. Training Loop
    print("\n--- Starting Model Training ---")
    best_macro_f1 = 0.0
    output_dir = os.path.join(base_dir, "results", f"{args.model_name.replace('/', '_')}_{args.train_script}")
    prob_dir = os.path.join(base_dir, "results", "probabilities", f"{args.model_name.replace('/', '_')}_{args.train_script}")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(prob_dir, exist_ok=True)
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids.to(device))
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            if step % 25 == 0 or step == len(train_loader):
                print(f"Epoch [{epoch}/{args.epochs}] | Batch [{step}/{len(train_loader)}] | Avg Batch Loss: {total_loss / step:.4f}", flush=True)
                
        # Evaluate on In-Script Calibration set
        val_metrics, _ = evaluate_model(model, cal_in_loader, device)
        print(f"--> Epoch {epoch} Calibration (In-Script) -> Acc: {val_metrics['accuracy']:.4f} | Macro-F1: {val_metrics['macro_f1']:.4f}", flush=True)
        
        if val_metrics['macro_f1'] > best_macro_f1:
            best_macro_f1 = val_metrics['macro_f1']
            print(f"--> Saved best checkpoint (Macro-F1: {best_macro_f1:.4f})", flush=True)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            
    print("\n--- Training Complete. Performing Final In-Script & Cross-Script Evaluation ---", flush=True)
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    
    # 7. Extract Probabilities and Final Metrics
    test_in_metrics, test_in_probs = evaluate_model(best_model, test_in_loader, device)
    test_cross_metrics, test_cross_probs = evaluate_model(best_model, test_cross_loader, device)
    cal_in_metrics, cal_in_probs = evaluate_model(best_model, cal_in_loader, device)
    cal_cross_metrics, cal_cross_probs = evaluate_model(best_model, cal_cross_loader, device)
    
    print("\n" + "="*50)
    print(f"IN-SCRIPT TEST RESULTS ({args.train_script.upper()} -> {args.train_script.upper()}):")
    print(f"  Accuracy:    {test_in_metrics['accuracy']:.4f}")
    print(f"  Macro-F1:    {test_in_metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1: {test_in_metrics['weighted_f1']:.4f}")
    
    print("\nCROSS-SCRIPT TRANSFER TEST RESULTS (" + f"{args.train_script.upper()} -> {cross_script_name.upper()}):")
    print(f"  Accuracy:    {test_cross_metrics['accuracy']:.4f}")
    print(f"  Macro-F1:    {test_cross_metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1: {test_cross_metrics['weighted_f1']:.4f}")
    
    f1_gap = test_in_metrics['macro_f1'] - test_cross_metrics['macro_f1']
    print(f"\n--> SCRIPT GENERALIZATION GAP (Macro-F1 drop): {f1_gap:+.4f}")
    print("="*50)
    
    # 8. Save Metrics Report and Softmax Probabilities
    report = {
        "model_name": args.model_name,
        "train_script": args.train_script,
        "cross_script": cross_script_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "in_script_test_metrics": test_in_metrics,
        "cross_script_test_metrics": test_cross_metrics,
        "generalization_f1_gap": float(f1_gap)
    }
    
    report_file = os.path.join(output_dir, "evaluation_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved evaluation report to: {report_file}")
    
    np.save(os.path.join(prob_dir, "cal_probs_in_script.npy"), cal_in_probs)
    np.save(os.path.join(prob_dir, "cal_probs_cross_script.npy"), cal_cross_probs)
    np.save(os.path.join(prob_dir, "test_probs_in_script.npy"), test_in_probs)
    np.save(os.path.join(prob_dir, "test_probs_cross_script.npy"), test_cross_probs)
    np.save(os.path.join(prob_dir, "cal_labels.npy"), df_cal['label_id'].values)
    np.save(os.path.join(prob_dir, "test_labels.npy"), df_test['label_id'].values)
    print(f"Saved calibration and test probability tensors to: {prob_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multilingual Mental Health Severity Classifier")
    parser.add_argument("--model_name", type=str, default="bert-base-multilingual-cased",
                        choices=["bert-base-multilingual-cased", "xlm-roberta-base"],
                        help="Pretrained transformer model backbone")
    parser.add_argument("--train_script", type=str, default="roman", choices=["roman", "urdu"],
                        help="Source script for training (roman or urdu)")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--max_length", type=int, default=64, help="Max token sequence length")
    parser.add_argument("--freeze_layers", type=int, default=8, help="Number of bottom layers to freeze for CPU efficiency")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    train_and_evaluate(args)

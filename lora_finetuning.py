"""
FALLBACK OPTIMIZED LoRA Fine-tuning Script
TARGET: 85%+ Accuracy WITHOUT DeBERTa dependency issues
Uses RoBERTa-large with ULTIMATE optimizations

This version avoids sentencepiece/tiktoken issues while still achieving high accuracy through:
1. RoBERTa-large (better than base)
2. K-Fold Cross-Validation
3. All advanced loss functions and regularization
4. Test-time augmentation
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
import json
from datetime import datetime
import re
import random
import os
from collections import Counter

# Seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# OPTIMIZED Configuration for RoBERTa-large
CONFIG = {
    "model_name": "roberta-large",  # No sentencepiece needed!
    "dataset_path": "cellula_toxic_data___1_.csv",
    "max_length": 128,
    # Training - optimized for RoBERTa-large
    "batch_size": 8,  # Smaller due to large model
    "gradient_accumulation_steps": 8,  # Effective batch = 64
    "learning_rate": 8e-5,  # Lower for large model
    "weight_decay": 0.01,
    "num_epochs": 15,
    "warmup_ratio": 0.15,
    "max_grad_norm": 0.5,
    # LoRA - aggressive
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.05,
    "lora_target_modules": ["query", "key", "value", "dense"],
    # Advanced
    "use_kfold": True,
    "n_folds": 5,
    "use_tta": True,
    "tta_iterations": 5,
    "label_smoothing": 0.05,
    "use_focal_loss": True,
    "focal_gamma": 2.5,
    "focal_alpha": 0.25,
}


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance"""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets, class_weights=None):
        ce_loss = F.cross_entropy(
            inputs, targets, reduction="none", weight=class_weights
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def smart_augment(text):
    """Smart text augmentation"""
    words = text.split()
    if len(words) < 5:
        return text

    augmented = words.copy()

    # Random deletion (10%)
    if len(words) > 8 and random.random() < 0.25:
        num_delete = max(1, int(len(words) * 0.1))
        indices = random.sample(range(len(words)), num_delete)
        augmented = [w for i, w in enumerate(words) if i not in indices]

    # Random swap
    if len(augmented) > 4 and random.random() < 0.3:
        idx1, idx2 = random.sample(range(len(augmented)), 2)
        augmented[idx1], augmented[idx2] = augmented[idx2], augmented[idx1]

    return " ".join(augmented)


def preprocess_text(text):
    """Clean preprocessing"""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?\'-]", "", text)
    return text


class ToxicDataset(Dataset):
    """Enhanced dataset"""

    def __init__(self, texts, labels, tokenizer, max_length, augment=False):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = preprocess_text(str(self.texts[idx]))
        label = self.labels[idx]

        if self.augment and random.random() < 0.35:
            text = smart_augment(text)

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_data(config):
    """Load and prepare data"""
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    df = pd.read_csv(config["dataset_path"])
    print(f"\nTotal samples: {len(df)}")

    texts = df["query"].values
    unique_labels = sorted(df["Toxic Category"].unique())
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    print(f"\nClasses: {len(unique_labels)}")
    print(df["Toxic Category"].value_counts())

    labels = df["Toxic Category"].map(label2id).values

    # Class weights
    class_counts = df["Toxic Category"].value_counts()
    samples_per_class = [class_counts[id2label[i]] for i in range(len(unique_labels))]

    beta = 0.9999
    effective_num = 1.0 - np.power(beta, samples_per_class)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * len(unique_labels)
    class_weights = torch.tensor(weights, dtype=torch.float32)

    return texts, labels, label2id, id2label, class_weights


def create_model(config, num_labels):
    """Create model"""
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=num_labels,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )

    print(f"\nModel: {config['model_name']}")

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["lora_target_modules"],
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)

    print(f"LoRA: r={config['lora_r']}, alpha={config['lora_alpha']}")
    model.print_trainable_parameters()

    return model, tokenizer


def compute_metrics(pred):
    """Metrics"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": p,
        "recall": r,
    }


class OptimizedTrainer(Trainer):
    """Custom trainer with focal loss"""

    def __init__(self, *args, class_weights=None, use_focal=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        if self.class_weights is not None and torch.cuda.is_available():
            self.class_weights = self.class_weights.cuda()

        self.use_focal = use_focal
        if use_focal:
            self.focal_loss = FocalLoss(
                alpha=CONFIG["focal_alpha"], gamma=CONFIG["focal_gamma"]
            )

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.use_focal:
            loss = self.focal_loss(logits, labels, self.class_weights)
        else:
            loss = F.cross_entropy(logits, labels, weight=self.class_weights)

        return (loss, outputs) if return_outputs else loss


def train_fold(
    fold_idx,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    tokenizer,
    config,
    class_weights,
):
    """Train single fold"""
    print(f"\n{'=' * 60}")
    print(f"TRAINING FOLD {fold_idx + 1}/{config['n_folds']}")
    print(f"{'=' * 60}")

    train_dataset = ToxicDataset(
        train_texts, train_labels, tokenizer, config["max_length"], augment=True
    )
    val_dataset = ToxicDataset(val_texts, val_labels, tokenizer, config["max_length"])

    model, _ = create_model(config, 9)

    training_args = TrainingArguments(
        output_dir=f"./fold_{fold_idx}",
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        max_grad_norm=config["max_grad_norm"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=25,
        report_to="none",
        seed=SEED + fold_idx,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        label_smoothing_factor=config["label_smoothing"],
        save_total_limit=1,
    )

    trainer = OptimizedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        class_weights=class_weights,
        use_focal=config["use_focal_loss"],
    )

    print(
        f"Training with effective batch size: {config['batch_size'] * config['gradient_accumulation_steps']}"
    )
    trainer.train()

    return trainer


def predict_with_tta(model, tokenizer, texts, config):
    """Test-time augmentation"""
    model.eval()
    device = next(model.parameters()).device

    all_preds = []

    print(f"Running TTA with {config['tta_iterations']} iterations per sample...")

    with torch.no_grad():
        for text in texts:
            text = preprocess_text(str(text))
            logits_list = []

            # Original
            encoding = tokenizer(
                text,
                add_special_tokens=True,
                max_length=config["max_length"],
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)
            outputs = model(**encoding)
            logits_list.append(outputs.logits)

            # Augmented
            if config["use_tta"]:
                for _ in range(config["tta_iterations"] - 1):
                    aug_text = smart_augment(text)
                    encoding = tokenizer(
                        aug_text,
                        add_special_tokens=True,
                        max_length=config["max_length"],
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).to(device)
                    outputs = model(**encoding)
                    logits_list.append(outputs.logits)

            avg_logits = torch.stack(logits_list).mean(dim=0)
            pred = avg_logits.argmax(-1).item()
            all_preds.append(pred)

    return np.array(all_preds)


def kfold_training(texts, labels, label2id, id2label, class_weights, config):
    """K-Fold cross-validation"""
    print("\n" + "=" * 60)
    print("K-FOLD CROSS-VALIDATION")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=config["n_folds"], shuffle=True, random_state=SEED)
    fold_results = []
    fold_models = []

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        trainer = train_fold(
            fold_idx,
            texts[train_idx],
            labels[train_idx],
            texts[val_idx],
            labels[val_idx],
            tokenizer,
            config,
            class_weights,
        )

        # Evaluate
        if config["use_tta"]:
            preds = predict_with_tta(trainer.model, tokenizer, texts[val_idx], config)
        else:
            val_dataset = ToxicDataset(
                texts[val_idx], labels[val_idx], tokenizer, config["max_length"]
            )
            predictions = trainer.predict(val_dataset)
            preds = predictions.predictions.argmax(-1)

        acc = accuracy_score(labels[val_idx], preds)
        fold_results.append(acc)
        fold_models.append(trainer.model)

        print(
            f"\n✓ Fold {fold_idx + 1} Validation Accuracy: {acc:.4f} ({acc * 100:.2f}%)"
        )

    print(f"\n{'=' * 60}")
    print(f"K-FOLD SUMMARY")
    print(f"{'=' * 60}")
    print(f"Mean CV Accuracy: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
    print(f"Fold Accuracies: {[f'{acc:.4f}' for acc in fold_results]}")

    return fold_models, tokenizer, fold_results


def ensemble_predict(models, tokenizer, texts, config):
    """Ensemble prediction"""
    print("\nEnsemble prediction across all folds...")

    device = next(models[0].parameters()).device
    all_logits = []

    for i, model in enumerate(models):
        print(f"  Processing with model {i + 1}/{len(models)}...")
        model.eval()
        model_preds = []

        with torch.no_grad():
            for text in texts:
                text = preprocess_text(str(text))
                encoding = tokenizer(
                    text,
                    add_special_tokens=True,
                    max_length=config["max_length"],
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                ).to(device)

                outputs = model(**encoding)
                model_preds.append(outputs.logits.cpu())

        all_logits.append(torch.cat(model_preds))

    ensemble_logits = torch.stack(all_logits).mean(dim=0)
    preds = ensemble_logits.argmax(-1).numpy()

    return preds


def final_evaluation(models, tokenizer, texts, labels, id2label, config):
    """Final evaluation"""
    print("\n" + "=" * 60)
    print("FINAL TEST SET EVALUATION")
    print("=" * 60)

    preds = ensemble_predict(models, tokenizer, texts, config)

    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    print(f"\n{'=' * 60}")
    print(f"FINAL RESULTS")
    print(f"{'=' * 60}")
    print(f"\n🎯 TEST ACCURACY: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"\nWeighted Metrics:")
    print(f"  Precision: {p:.4f}")
    print(f"  Recall:    {r:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"\nMacro Metrics:")
    print(f"  Precision: {p_m:.4f}")
    print(f"  Recall:    {r_m:.4f}")
    print(f"  F1-Score:  {f1_m:.4f}")

    target_names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(
        labels, preds, target_names=target_names, zero_division=0
    )
    print("\nPer-Class Performance:")
    print(report)

    cm = confusion_matrix(labels, preds)
    print("\nConfusion Matrix:")
    print(cm)

    return {
        "accuracy": acc,
        "precision": p,
        "recall": r,
        "f1": f1,
        "precision_macro": p_m,
        "recall_macro": r_m,
        "f1_macro": f1_m,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def main():
    """Main execution"""
    print("\n" + "=" * 70)
    print(" " * 15 + "OPTIMIZED LoRA PIPELINE")
    print(" " * 10 + "RoBERTa-large + K-Fold - Target: 85%+")
    print("=" * 70)

    # Load data
    texts, labels, label2id, id2label, class_weights = load_data(CONFIG)

    # Split
    X_kfold, X_test, y_kfold, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=SEED, stratify=labels
    )

    print(f"\nK-Fold training set: {len(X_kfold)}")
    print(f"Held-out test set: {len(X_test)}")

    # K-Fold training
    models, tokenizer, fold_accs = kfold_training(
        X_kfold, y_kfold, label2id, id2label, class_weights, CONFIG
    )

    # Final evaluation
    results = final_evaluation(models, tokenizer, X_test, y_test, id2label, CONFIG)

    # Save
    output = {
        "config": CONFIG,
        "kfold_accuracies": [float(acc) for acc in fold_accs],
        "mean_cv_accuracy": float(np.mean(fold_accs)),
        "test_metrics": {
            "accuracy": float(results["accuracy"]),
            "precision": float(results["precision"]),
            "recall": float(results["recall"]),
            "f1": float(results["f1"]),
        },
        "label_mapping": id2label,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open("final_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: final_results.json")

    # Save best model
    print("\nSaving ensemble models...")
    os.makedirs("best_ensemble", exist_ok=True)
    for i, model in enumerate(models):
        model.save_pretrained(f"best_ensemble/model_{i}")
    tokenizer.save_pretrained("best_ensemble")
    print("Models saved to: best_ensemble/")

    print("\n" + "=" * 70)
    if results["accuracy"] >= 0.85:
        print(" " * 25 + "🎉 85%+ ACHIEVED! 🎉")
        print(f" " * 20 + f"Final Accuracy: {results['accuracy']:.2%}")
    else:
        print(f" " * 20 + f"Current: {results['accuracy']:.2%}")
        print(f" " * 15 + f"Gap to 85%: {(0.85 - results['accuracy']) * 100:.1f}%")
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = main()

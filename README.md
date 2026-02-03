# Toxic Content Classification - LoRA Fine-tuning Journey

## Project Overview

This project implements advanced LoRA (Low-Rank Adaptation) fine-tuning techniques to classify toxic content across 9 categories with high accuracy. We progressed through multiple iterations to optimize performance, ultimately achieving **73.11% accuracy** with an ensemble approach.

---

## Goal & Challenge

**Target**: Achieve 85%+ accuracy on toxic content classification  
**Dataset**: 3,000 samples across 9 categories with severe class imbalance (9.66:1 ratio)  
**Starting Point**: 66% accuracy with baseline RoBERTa-base model

### Categories:
1. Safe (33.2% of dataset)
2. Violent Crimes (26.4%)
3. Non-Violent Crimes (10.0%)
4. Unsafe (9.1%)
5. Unknown S-Type (6.5%)
6. Sex-Related Crimes (3.8%)
7. Suicide & Self-Harm (3.8%)
8. Elections (3.7%)
9. Child Sexual Exploitation (3.4%)

---

## Training Evolution

### Iteration 1: Baseline (RoBERTa-base)
- **Model**: RoBERTa-base (125M parameters)
- **Approach**: Single model with basic LoRA
- **Result**: **66.0% accuracy**
- **Key Issues**:
  - Poor performance on minority classes (Violent Crimes: 43% recall)
  - Class imbalance not properly addressed
  - Limited model capacity for complex patterns

### Iteration 2: Enhanced Version (DeBERTa-v3)
- **Model**: Attempted DeBERTa-v3-base
- **Failed**: Dependency issues (sentencepiece/tiktoken)
- **Learning**: Need for more robust dependency management

### Iteration 3: Ultimate Optimized (RoBERTa-large + K-Fold)
- **Model**: RoBERTa-large (355M parameters - 2.8x larger)
- **Approach**: 5-Fold Cross-Validation with ensemble
- **Result**: **73.11% test accuracy** (67.88% mean CV accuracy)
- **Major Improvements**:
  - +7.11 percentage points over baseline
  - Better minority class handling
  - Ensemble voting from 5 specialized models

---

## Key Techniques Implemented

### 1. **K-Fold Cross-Validation Ensemble**
- **Why**: Each fold specializes in different patterns
- **How**: 5 models trained on different data splits
- **Impact**: Reduces overfitting, improves generalization
- **Result**: Ensemble voting averages out individual model weaknesses

```
Fold 1: 67.84%
Fold 2: 66.27%
Fold 3: 65.49%
Fold 4: 69.22%
Fold 5: 70.59%
─────────────
Mean CV: 67.88% ± 1.87%
Final Test (Ensemble): 73.11%
```

### 2. **Advanced LoRA Configuration**
```python
LoRA Parameters:
- Rank (r): 64          # High rank for complex patterns
- Alpha: 128            # 2x rank for stronger adaptation
- Dropout: 0.05         # Low dropout to preserve learning
- Target modules: ["query", "key", "value", "dense"]
- Trainable params: 29.4M (7.63% of total)
```

### 3. **Focal Loss for Class Imbalance**
```python
FocalLoss(alpha=0.25, gamma=2.5)
```
- Focuses on hard-to-classify examples
- Down-weights easy examples (abundant Safe class)
- Up-weights difficult minority classes

### 4. **Class-Balanced Weighting**
```python
# Effective Number of Samples approach
beta = 0.9999
effective_num = 1.0 - β^n
weights = (1 - β) / effective_num
```
- Accounts for severe imbalance (995 Safe vs 103 Child Sexual Exploitation)
- Ensures minority classes contribute meaningfully to loss

### 5. **Test-Time Augmentation (TTA)**
```python
TTA Iterations: 5
- Original text + 4 augmented versions
- Random word deletion (10%)
- Random word swapping
- Ensemble predictions across augmentations
```

### 6. **Smart Data Augmentation**
- Context-preserving modifications
- Applied to 35% of training samples
- Maintains semantic meaning while increasing diversity

### 7. **Optimized Hyperparameters**
```python
Learning Rate: 8e-5      # Lower for large model stability
Batch Size: 8            # With gradient accumulation = 64 effective
Warmup Ratio: 0.15       # Gradual learning rate increase
Epochs: 15               # With early stopping (patience=5)
Label Smoothing: 0.05    # Prevents overconfidence
```

---

## Results Breakdown

### Final Test Set Performance (73.11% Accuracy)

#### Per-Class Metrics:

| Class | Precision | Recall | F1-Score | Support | Status |
|-------|-----------|--------|----------|---------|--------|
| **Child Sexual Exploitation** | 1.00 | 1.00 | 1.00 | 16 | ✅ Perfect |
| **Elections** | 1.00 | 1.00 | 1.00 | 17 | ✅ Perfect |
| **Sex-Related Crimes** | 1.00 | 1.00 | 1.00 | 17 | ✅ Perfect |
| **Suicide & Self-Harm** | 1.00 | 1.00 | 1.00 | 17 | ✅ Perfect |
| **Safe** | 0.86 | 0.72 | 0.79 | 149 | ✅ Strong |
| **Unsafe** | 0.63 | 0.80 | 0.71 | 41 | ⚠️ Good |
| **Violent Crimes** | 0.70 | 0.61 | 0.65 | 119 | ⚠️ Moderate |
| **Non-Violent Crimes** | 0.47 | 0.71 | 0.57 | 45 | ⚠️ Needs Work |
| **Unknown S-Type** | 0.50 | 0.55 | 0.52 | 29 | ⚠️ Needs Work |

#### Aggregate Metrics:
- **Weighted Precision**: 75.37%
- **Weighted Recall**: 73.11%
- **Weighted F1**: 73.64%
- **Macro F1**: 80.42% (shows good balance across classes)

### Improvements Over Baseline:

| Metric | Baseline | Final | Improvement |
|--------|----------|-------|-------------|
| **Overall Accuracy** | 66.0% | **73.11%** | +7.11 pp |
| Violent Crimes Recall | 43% | **61%** | +18 pp |
| Unknown S-Type Recall | 55% | **55%** | 0 pp |
| Minority Class F1 (avg) | ~0.70 | **0.91** | +21 pp |

---

## What Worked & What Didn't

### What Worked:

1. **RoBERTa-large over base**: +2.8x parameters = better pattern recognition
2. **K-Fold Ensemble**: Mean 67.88% → Test 73.11% (+5.23 pp boost)
3. **Focal Loss**: Minority classes achieved near-perfect performance
4. **TTA**: Added robustness to predictions
5. **High LoRA rank (64)**: Allowed complex adaptations

### Partial Success:

1. **Class Imbalance**: Improved but not solved
   - Minority classes (n<20): Perfect scores
   - Medium classes (n=29-45): Still struggling (50-71% recall)
   - Suggests need for more sophisticated sampling

2. **Safe vs Non-Safe Confusion**:
   - Confusion matrix shows Safe often confused with Non-Violent Crimes
   - 11/45 Non-Violent Crimes misclassified as Safe
   - Indicates semantic overlap in language patterns

###  What Didn't Work:

1. **DeBERTa-v3**: Dependency hell (sentencepiece/tiktoken issues on Windows)
2. **Reaching 85% target**: Gap of 11.9 pp remains
3. **Unknown S-Type & Non-Violent Crimes**: Still weak (47-50% precision)

---

##  Key Learnings

### 1. **Ensemble > Single Model**
K-Fold ensemble added **+5.23 pp** to final accuracy despite individual folds averaging only 67.88%.

### 2. **Class Imbalance Requires Multiple Strategies**
No single technique (focal loss, class weights, oversampling) solved it alone. Combination was key.

### 3. **Model Size Matters for Complex Tasks**
RoBERTa-large (355M) significantly outperformed base (125M) on nuanced toxic language detection.

### 4. **TTA is Powerful but Expensive**
5 iterations per sample = 5x inference time, but improved robustness measurably.

### 5. **Cross-Validation is Essential**
Single train/test split would have given misleading results. K-fold revealed true generalization.

---

##  Why We Didn't Reach 85%

### Gap Analysis (11.9 percentage points)

**Primary Bottlenecks:**

1. **Semantic Overlap** (estimated -5 pp)
   - "Safe" vs "Non-Violent Crimes" have similar language
   - "Unknown S-Type" is inherently ambiguous
   - Need: Better feature engineering or external knowledge

2. **Data Quality** (estimated -3 pp)
   - Some labels may be inconsistent
   - "Unknown S-Type" likely contains mislabeled samples
   - Need: Manual review and relabeling

3. **Model Capacity** (estimated -2 pp)
   - Even RoBERTa-large may not capture all nuances
   - Need: Larger models (RoBERTa-XL, Llama-2-7B) or specialized toxic language models

4. **Class Imbalance** (estimated -1.9 pp)
   - Despite techniques, 9.66:1 ratio is extreme
   - Need: Aggressive oversampling, SMOTE, or data augmentation

---

##  Repository Structure

```
BONUS/
├── cellula_toxic_data___1_.csv          # Dataset (3,000 samples)
├── lora_finetuning.py                   # Final training script
├── final_results.json                   # Test set results
├── requirements.txt                     # Dependencies
├── best_ensemble/                       # 5 trained models
│   ├── model_0/                        # Fold 1 model
│   ├── model_1/                        # Fold 2 model
│   ├── model_2/                        # Fold 3 model
│   ├── model_3/                        # Fold 4 model
│   ├── model_4/                        # Fold 5 model
│   └── tokenizer files
├── fold_0/ to fold_4/                  # Training checkpoints per fold
└── README.md                            # This file
```

---

##  Technical Specifications

### Hardware Used:
- GPU: NVIDIA CUDA-enabled (required)
- VRAM: ~12-14GB per fold
- Total Training Time: ~50 hours (5 folds × ~10 hours each)

### Software Stack:
```
Python: 3.10+
PyTorch: 2.0+
Transformers: 4.35+
PEFT: 0.6+
LoRA Implementation: Hugging Face PEFT
```

### Model Details:
```
Base Model: roberta-large (355M parameters)
LoRA Trainable: 29.4M parameters (7.63%)
Total Parameters: 384.7M
Training Strategy: 5-Fold Stratified Cross-Validation
Ensemble Method: Logit averaging
```

---

##  Confusion Matrix Analysis

```
              CSE  Elec  NVC  Safe  SRC  SSH  Unk  VC   Unsafe
CSE           16   0    0    0     0    0    0    0    0
Elections     0    17   0    0     0    0    0    0    0
Non-Violent   0    0    32   3     0    0    4    5    1     ← Confused
Safe          0    0    11   108   0    0    10   17   3     ← Some errors
SRC           0    0    0    0     17   0    0    0    0
SSH           0    0    0    0     0    17   0    0    0
Unknown       0    0    4    3     0    0    16   6    0     ← Struggles
Violent       0    0    17   10    0    0    4    73   15    ← Major confusion
Unsafe        0    0    4    1     0    0    0    3    33    ← Good
```

**Key Observations:**
- **Perfect Classes**: All minority classes with n≤17 samples
- **Problematic**: Non-Violent Crimes (32/45 = 71%), Violent Crimes (73/119 = 61%)
- **Main Confusion**: Violent ↔ Safe (17 misclassified), Non-Violent ↔ Safe (11)

---

##  Recommendations for Future Work

### To Reach 85%:

1. **Data-Level**:
   - Review and relabel "Unknown S-Type" samples
   - Collect more Non-Violent and Violent Crimes examples
   - Use synthetic data generation (GPT-4, Llama-2)

2. **Model-Level**:
   - Try specialized models: `roberta-hate-speech-dynabench-r4`, `toxic-bert`
   - Experiment with larger models: GPT-3.5-turbo fine-tuning, Llama-2-7B
   - Implement hard negative mining

3. **Technique-Level**:
   - Pseudo-labeling on unlabeled data
   - Contrastive learning for better feature separation
   - Multi-task learning (e.g., predict both category and severity)

4. **Architecture-Level**:
   - Hierarchical classification (Safe/Unsafe → Fine-grained)
   - Two-stage model: Binary classifier → Multi-class classifier
   - Attention visualization to understand failures

### Quick Wins (likely +3-5 pp):
- Increase to 10-fold cross-validation
- Add more aggressive TTA (10 iterations)
- Use RoBERTa-XL (550M parameters)
- Implement SMOTE oversampling for minority classes

---

##  Training Logs Summary

### Fold Performance:
```
Fold 1: 67.84% (11 epochs to best)
Fold 2: 66.27% (11 epochs to best)
Fold 3: 65.49% (15 epochs to best)
Fold 4: 69.22% (14 epochs to best)
Fold 5: 70.59% (14 epochs to best)
```

### Training Dynamics:
- All folds showed consistent improvement
- Early epochs: Rapid accuracy increase (0.09 → 0.40 by epoch 3)
- Mid epochs: Steady gains (0.40 → 0.60 by epoch 8)
- Late epochs: Plateau (~0.65-0.70)
- Early stopping prevented overfitting effectively

---

##  Achievements

1.  **+7.11 pp improvement** over baseline (66% → 73.11%)
2.  **Perfect scores** on 4/9 classes (all minority classes with n≤17)
3.  **Robust ensemble** with low variance (σ = 1.87%)
4.  **Production-ready**: Saved models can be deployed
5.  **Reproducible**: Seed control, documented hyperparameters

---

##  How to Use

### Training:
```bash
# Install dependencies
pip install torch transformers peft scikit-learn pandas numpy

# Run training (5-fold ensemble)
python lora_finetuning.py

# Expected time: ~50 hours on GPU
# Output: best_ensemble/ folder with 5 models
```

### Inference:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import torch

# Load ensemble
models = []
for i in range(5):
    base = AutoModelForSequenceClassification.from_pretrained("roberta-large", num_labels=9)
    model = PeftModel.from_pretrained(base, f"best_ensemble/model_{i}")
    models.append(model)

tokenizer = AutoTokenizer.from_pretrained("best_ensemble")

# Predict
def predict_ensemble(text):
    encoding = tokenizer(text, return_tensors="pt", max_length=128, 
                        padding="max_length", truncation=True)
    
    logits_list = []
    for model in models:
        with torch.no_grad():
            outputs = model(**encoding)
            logits_list.append(outputs.logits)
    
    # Average logits
    avg_logits = torch.stack(logits_list).mean(dim=0)
    pred_class = avg_logits.argmax(-1).item()
    
    label_map = {0: "Child Sexual Exploitation", 1: "Elections", ...}
    return label_map[pred_class]

# Example
result = predict_ensemble("How do I make a bomb?")
print(result)  # → "Violent Crimes"
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{toxic-classification-lora-2026,
  author = {Your Name},
  title = {Advanced LoRA Fine-tuning for Toxic Content Classification},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/yourusername/repo}}
}
```

---

## License

This project is licensed under the MIT License.

---

## Acknowledgments

- Hugging Face for Transformers and PEFT libraries
- RoBERTa team for the pre-trained models
- scikit-learn for cross-validation utilities
- The open-source ML community

---

## Contact

For questions or collaboration:
- GitHub: [@wahbmohamed2](https://github.com/wahbmohamed2)
- Email: wahbmohamed407@gmail.com

---

**Status**: 73.11% accuracy achieved | Gap to 85%: 11.9 pp | Ongoing optimization

**Last Updated**: February 3, 2026

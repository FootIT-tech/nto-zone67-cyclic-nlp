# nto-zone67-cyclic-nlp
NLP solution for cyclic string binary classification ("Zone 67", NTO Big Data &amp; ML 2026/27): custom Cyclic Kneser-Ney LM, NB-SVM, TF-IDF stacking, and RoBERTa with rotation TTA.
# 🛸 Zone 67 — Cyclic String Classification (NTO Big Data & ML 2026/27)

Solution for the **Zone 67** NLP task from the **National Technological Olympiad (NTO) 2026/27 — Big Data & Machine Learning** (Stage 2).

## 📌 Problem Statement
The dataset consists of text strings originally inscribed in a **circle** (inside or outside an object) and cut at an arbitrary position. Because the strings are cyclic, the start and end characters are adjacent, and boundary tokens may be split.
- **Task:** Binary classification (`inside` vs `outside`)
- **Metric:** Macro F1-score ($\times 100$)
- **Dataset:** 30,255 train samples / 10,000 test samples (leading/trailing spaces are significant)

## 💡 Key Ideas & Feature Engineering
1. **Cyclic Wrapping (`wrap(s, k) = s + s[:k]`):** Restores character n-grams across the cut boundary without losing local context.
2. **Direction Symmetry Test:** Built forward and reverse cyclic Kneser-Ney language models to test whether `inside`/`outside` strings are mirrored — confirmed directional symmetry experimentally.
3. **On-the-fly Rotation Augmentation & TTA:** Randomly rotating strings during transformer training and averaging predictions over $K$ uniform rotations at inference time (Test-Time Augmentation).

## 📊 Experiments & 5-Fold Stratified CV Results

| Model | Description | CV Macro F1 | $\Delta$ vs Baseline |
| :--- | :--- | :---: | :---: |
| **Baseline** | CountVectorizer (char 1–3) + MultinomialNB | 58.28 | +0.00 |
| **M1 (Char-LM)** | Custom Cyclic Interpolated Kneser-Ney ($n=4$) | 61.38 | +3.10 |
| **M5 (Meta)** | Domain & structural features + LightGBM | 59.56 | +1.28 |
| **M3 (NB-SVM)** | Binary char 1–6 + Log-Count Ratio + LogReg ($C=0.1$) | 62.70 | +4.42 |
| **M2 (TF-IDF)** | Sublinear TF-IDF (char 1–7, wrap) + LogReg ($C=1.0$) | 63.04 | +4.75 |
| **Level-2 Stacker** | LightGBM stacking over M1 + M2 + M3 + M5 + threshold tuning | 64.28 | +5.99 |
| **Transformer** | `roberta-base` + cyclic wrap + rotation aug + TTA-4 | **72.50** | **+14.22** |

## 🚀 How to Run
```bash
pip install -r requirements.txt
python src/classical_stacking.py

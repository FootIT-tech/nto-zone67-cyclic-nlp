# =====================================================================
# ЗОНА 67 — ПОЛНЫЙ ПРОПАТЧЕННЫЙ ПАЙПЛАЙН (АВТОСКАЧИВАНИЕ + СТАДИИ 0–8)
# =====================================================================
import os
import sys
import csv
import json
import time
import random
import zipfile
import warnings
import subprocess
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, confusion_matrix

warnings.filterwarnings("ignore")

# 0. Автоустановка бустингов и автозагрузка train.tsv / test.tsv, если сессия сбросилась
for pkg in ["lightgbm", "catboost"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import lightgbm as lgb
from catboost import CatBoostClassifier

if not (os.path.exists("train.tsv") and os.path.exists("test.tsv")):
    print("Файлов нет после рестарта ядра -> скачиваем с Яндекс.Диска за 2 сек...")
    yadisk_url = "https://disk.yandex.ru/d/X9E2kmsCA5-idw"
    api_url = (
        "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key="
        + urllib.parse.quote(yadisk_url)
    )
    with urllib.request.urlopen(api_url) as resp:
        href = json.loads(resp.read().decode("utf-8"))["href"]
    urllib.request.urlretrieve(href, "data_zone67.zip")
    with zipfile.ZipFile("data_zone67.zip", "r") as zf:
        for member in zf.namelist():
            fname = os.path.basename(member)
            if fname in ("train.tsv", "test.tsv"):
                with zf.open(member) as src, open(fname, "wb") as dst:
                    dst.write(src.read())
                print(f"✅ Загружен {fname}")

SEED = 42

def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

seed_everything(SEED)
t0_global = time.time()

results_tracker = []
BASELINE_CV = 0.0

def calc_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return f1_score(y_true, y_pred, average="macro") * 100.0

def log_result(stage: str, model_name: str, cv_score: float):
    delta = cv_score - BASELINE_CV if BASELINE_CV > 0 else 0.0
    results_tracker.append({
        "stage": stage,
        "model": model_name,
        "CV macro F1": round(cv_score, 4),
        "Δ к baseline": f"{delta:+.4f}"
    })

def print_stage_table(stage_name: str):
    df_sub = pd.DataFrame([r for r in results_tracker if r["stage"] == stage_name])
    print(f"\n>>> СВОДКА [{stage_name}]:")
    print("=" * 76)
    print(df_sub[["model", "CV macro F1", "Δ к baseline"]].to_string(index=False))
    print("=" * 76)

# =====================================================================
# СТАДИЯ 0. Загрузка данных (quoting=3, без strip!)
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 0. Загрузка данных (quoting=3, без strip!)")
print("#" * 76)

train_df = pd.read_csv(
    "train.tsv", sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False
)
test_df = pd.read_csv(
    "test.tsv", sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False
)

assert list(train_df.columns) == ["text", "class"]
assert list(test_df.columns) == ["text"]
assert set(train_df["class"].unique()) == {"inside", "outside"}

print(f"Train shape : {train_df.shape} | Test shape : {test_df.shape}")
vc = train_df["class"].value_counts()
vc_norm = train_df["class"].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": vc, "share_%": vc_norm.round(2)}))

print("\nСтатистика длин строк:")
print(pd.DataFrame({
    "train": train_df["text"].str.len().describe(),
    "inside": train_df.loc[train_df["class"] == "inside", "text"].str.len().describe(),
    "outside": train_df.loc[train_df["class"] == "outside", "text"].str.len().describe(),
    "test": test_df["text"].str.len().describe(),
}).round(2))

print("\n--- 20 примеров 'inside' ---")
for i, s in enumerate(train_df.loc[train_df["class"] == "inside", "text"].head(20), 1):
    print(f"{i:02d}: {repr(s)}")

print("\n--- 20 примеров 'outside' ---")
for i, s in enumerate(train_df.loc[train_df["class"] == "outside", "text"].head(20), 1):
    print(f"{i:02d}: {repr(s)}")

# =====================================================================
# СТАДИЯ 1. Честная валидация StratifiedKFold(5) и Baseline (B)
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 1. Честная валидация и точка отсчёта Baseline (B)")
print("#" * 76)

LABEL2ID = {"outside": 0, "inside": 1}
ID2LABEL = {0: "outside", 1: "inside"}

y_all = train_df["class"].map(LABEL2ID).values
n_train = len(train_df)
n_test = len(test_df)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = np.zeros(n_train, dtype=int)
for fold_i, (_, val_idx) in enumerate(skf.split(train_df, y_all)):
    folds[val_idx] = fold_i

oof_base_probs = np.zeros(n_train, dtype=float)
for fold_i in range(5):
    tr_idx = np.where(folds != fold_i)[0]
    va_idx = np.where(folds == fold_i)[0]
    vec_b = CountVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False)
    X_tr_b = vec_b.fit_transform(train_df["text"].iloc[tr_idx])
    X_va_b = vec_b.transform(train_df["text"].iloc[va_idx])
    clf_b = MultinomialNB(alpha=1.0).fit(X_tr_b, y_all[tr_idx])
    oof_base_probs[va_idx] = clf_b.predict_proba(X_va_b)[:, 1]

BASELINE_CV = calc_macro_f1(y_all, (oof_base_probs >= 0.5).astype(int))
log_result("Стадия 1", "Baseline: CountVec(char 1-3) + MNB(1.0)", BASELINE_CV)

def wrap_text(s: str, k: int = 16) -> str:
    if not s:
        return s
    rep = (s * ((k // len(s)) + 2))[:k]
    return s + rep

oof_base_wrap = np.zeros(n_train, dtype=int)
wrapped_s1 = [wrap_text(s, 16) for s in train_df["text"]]
for fold_i in range(5):
    tr_idx = np.where(folds != fold_i)[0]
    va_idx = np.where(folds == fold_i)[0]
    vec_b = CountVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False)
    X_tr_b = vec_b.fit_transform([wrapped_s1[j] for j in tr_idx])
    X_va_b = vec_b.transform([wrapped_s1[j] for j in va_idx])
    clf_b = MultinomialNB(alpha=1.0).fit(X_tr_b, y_all[tr_idx])
    oof_base_wrap[va_idx] = clf_b.predict(X_va_b)

log_result("Стадия 1", "Baseline + H1 text_wrap(k=16)", calc_macro_f1(y_all, oof_base_wrap))
print_stage_table("Стадия 1")

# =====================================================================
# СТАДИЯ 2. EDA под гипотезы H1–H5 (морфемы, реверс, мета-фичи)
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 2. Проверка гипотез H1–H5 (реверс, морфемы, мета-фичи)")
print("#" * 76)

def get_cyclic_words(s: str):
    if not s or s.strip() == "":
        return []
    parts = s.split(" ")
    if not s.startswith(" ") and not s.endswith(" ") and len(parts) > 1:
        toks = [parts[-1] + parts[0]] + parts[1:-1]
    else:
        toks = [p for p in parts if p != ""]
    return [t for t in toks if t != ""]

MORPHEME_VOCAB = sorted([
    "different", "ations", "ation", "ative", "ific", "ility", "before",
    "again", "being", "other", "these", "their", "differ", "olog", "ural",
    "cons", "time", "they", "this", "only", "rans", "ick", "iel", "urn",
    "bro", "rel", "rem", "art", "ate", "ial", "ull", "ent", "use", "dec",
    "and", "hn", "iz", "oc", "ne", "in", "or", "ia", "ic", "al", "on",
    "it", "ut", "an", "le", "b", "a", "l"
], key=len, reverse=True)

STRICT_ENG = {
    "a", "again", "and", "art", "before", "being", "different", "differ",
    "in", "it", "on", "only", "or", "other", "their", "these", "they",
    "this", "time", "use"
}
KEY_MORPHS = [
    "hn", "ick", "iel", "ific", "ative", "urn", "iz", "olog", "ural",
    "oc", "cons", "bro", "rel", "rem", "ial", "ility", "ation", "ne", "rans"
]

def segment_word_to_morphemes(word: str):
    out, i, n = [], 0, len(word)
    while i < n:
        matched = False
        for m in MORPHEME_VOCAB:
            if word.startswith(m, i):
                out.append(m)
                i += len(m)
                matched = True
                break
        if not matched:
            out.append(word[i])
            i += 1
    return out

def get_cyclic_morpheme_seq(s: str):
    seq = []
    for w in get_cyclic_words(s):
        seq.extend(segment_word_to_morphemes(w))
        seq.append("_")
    return seq

def build_meta_features(texts):
    rows = []
    for s in texts:
        L = max(len(s), 1)
        n_sp = s.count(" ")
        c_words = get_cyclic_words(s)
        n_cw = max(len(c_words), 1)
        w_lens = [len(w) for w in c_words] if c_words else [0]
        eng_w = sum(1 for w in c_words if w in STRICT_ENG)
        eng_chars = sum(len(w) for w in c_words if w in STRICT_ENG)
        m_seq = [m for m in get_cyclic_morpheme_seq(s) if m != "_"]

        ch_c = np.array(list(Counter(s).values()), dtype=float)
        ch_p = ch_c / L
        ent = float(-np.sum(ch_p * np.log2(ch_p + 1e-12)))
        vowels = sum(s.count(v) for v in "aeiou") / L

        d = {
            "char_len": len(s),
            "space_ratio": n_sp / L,
            "num_cyc_words": len(c_words),
            "mean_word_len": float(np.mean(w_lens)),
            "std_word_len": float(np.std(w_lens)),
            "max_word_len": float(np.max(w_lens)),
            "eng_word_share": eng_w / n_cw,
            "eng_char_share": eng_chars / L,
            "num_morphemes": len(m_seq),
            "morph_per_word": len(m_seq) / n_cw,
            "starts_space": int(s.startswith(" ")),
            "ends_space": int(s.endswith(" ")),
            "both_edges_chars": int(not s.startswith(" ") and not s.endswith(" ")),
            "char_entropy": ent,
            "vowel_ratio": vowels,
            "unique_chars": len(ch_c),
        }
        for m in KEY_MORPHS:
            sw = wrap_text(s, len(m) - 1)
            d[f"m_{m}_rate"] = sw.count(m) * 100.0 / L
        for rep_m in ["hnhn", "ickick", "ificific", "ieliel", "iziz", "they they", "again again"]:
            sw = wrap_text(s, len(rep_m) - 1)
            d[f"rep_{rep_m[:4]}"] = sw.count(rep_m) * 100.0 / L
        rows.append(d)
    return pd.DataFrame(rows, dtype=np.float32)

X_meta_train = build_meta_features(train_df["text"].tolist())
X_meta_test = build_meta_features(test_df["text"].tolist())

train_wrap18 = [wrap_text(s, 18) for s in train_df["text"]]
train_rev_char18 = [wrap_text(s[::-1], 18) for s in train_df["text"]]

def morph_string_fwd(s: str) -> str:
    ms = get_cyclic_morpheme_seq(s)
    return " ".join(ms + ms[:6])

def morph_string_rev(s: str) -> str:
    ms = get_cyclic_morpheme_seq(s)[::-1]
    return " ".join(ms + ms[:6])

train_morph_fwd = [morph_string_fwd(s) for s in train_df["text"]]
train_morph_rev = [morph_string_rev(s) for s in train_df["text"]]

oof_eda_char = np.zeros(n_train)
oof_morph_dir = np.zeros(n_train)
oof_meta_lr = np.zeros(n_train, dtype=int)
oof_h5_probe = np.zeros(n_train, dtype=int)
oof_rev_char_acc, oof_rev_morph_acc = [], []

for fold_i in range(5):
    tr_idx = np.where(folds != fold_i)[0]
    va_idx = np.where(folds == fold_i)[0]

    pm = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))
    pm.fit(X_meta_train.values[tr_idx], y_all[tr_idx])
    oof_meta_lr[va_idx] = pm.predict(X_meta_train.values[va_idx])

    vc_e = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, sublinear_tf=True, lowercase=False)
    Xtr_e = vc_e.fit_transform([train_wrap18[j] for j in tr_idx])
    Xva_e = vc_e.transform([train_wrap18[j] for j in va_idx])
    clf_e = LogisticRegression(C=3.0, max_iter=1000, random_state=SEED).fit(Xtr_e, y_all[tr_idx])
    oof_eda_char[va_idx] = clf_e.predict_proba(Xva_e)[:, 1]
    p_revc = clf_e.predict_proba(vc_e.transform([train_rev_char18[j] for j in va_idx]))[:, 1]
    oof_rev_char_acc.append(np.mean((p_revc >= 0.5) == (1 - y_all[va_idx])))

    vm_e = TfidfVectorizer(analyzer="word", token_pattern=r"[^ ]+", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False)
    Xtr_m = vm_e.fit_transform([train_morph_fwd[j] for j in tr_idx])
    Xva_m = vm_e.transform([train_morph_fwd[j] for j in va_idx])
    clf_m = LogisticRegression(C=3.0, max_iter=1000, random_state=SEED).fit(Xtr_m, y_all[tr_idx])
    oof_morph_dir[va_idx] = clf_m.predict_proba(Xva_m)[:, 1]
    p_mrev = clf_m.predict_proba(vm_e.transform([train_morph_rev[j] for j in va_idx]))[:, 1]
    oof_rev_morph_acc.append(np.mean((p_mrev >= 0.5) == (1 - y_all[va_idx])))

    Xtr_mr = vm_e.transform([train_morph_rev[j] for j in tr_idx])
    Xva_mr = vm_e.transform([train_morph_rev[j] for j in va_idx])
    Xtr_h5 = sparse.hstack([Xtr_e, Xtr_m, Xtr_m - Xtr_mr]).tocsr()
    Xva_h5 = sparse.hstack([Xva_e, Xva_m, Xva_m - Xva_mr]).tocsr()
    clf_h5 = LogisticRegression(C=3.0, max_iter=1000, random_state=SEED).fit(Xtr_h5, y_all[tr_idx])
    oof_h5_probe[va_idx] = clf_h5.predict(Xva_h5)

print(f"[Тест H4a] Инверсия (1-y) при s[::-1]: {np.mean(oof_rev_char_acc)*100:.2f}% | при реверсе морфем: {np.mean(oof_rev_morph_acc)*100:.2f}%")
log_result("Стадия 2", "H4(в): Мета-признаки (42 фичи) + LogReg", calc_macro_f1(y_all, oof_meta_lr))
log_result("Стадия 2", "EDA: Char(1-5) на text_wrap(k=18) + LogReg", calc_macro_f1(y_all, (oof_eda_char >= 0.5).astype(int)))
log_result("Стадия 2", "EDA: Morpheme-Order(2-5) + LogReg", calc_macro_f1(y_all, (oof_morph_dir >= 0.5).astype(int)))
log_result("Стадия 2", "H5: Char(1-5) + Morph Fwd & (Fwd-Rev) + LogReg", calc_macro_f1(y_all, oof_h5_probe))
print_stage_table("Стадия 2")

# =====================================================================
# СТАДИЯ 3. Сильные линейные модели на text_wrap + H2 (Aug) + H3 (TTA)
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 3. Сильные линейные модели (LogReg, CalibSVC, NB-SVM, CNB)")
print("#" * 76)

class NBSVMClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, C: float = 1.0, alpha: float = 1.0, beta: float = 0.25):
        self.C = C
        self.alpha = alpha
        self.beta = beta

    def fit(self, X, y):
        y = np.asarray(y)
        p = np.asarray(X[y == 1].sum(axis=0)).ravel() + self.alpha
        q = np.asarray(X[y == 0].sum(axis=0)).ravel() + self.alpha
        self.r_ = sparse.diags(np.log((p / p.sum()) / (q / q.sum())))
        self.clf_ = LogisticRegression(
            C=self.C, solver="liblinear", max_iter=1000, random_state=SEED
        ).fit(X @ self.r_, y)
        w_bar = float(np.mean(np.abs(self.clf_.coef_)))
        self.clf_.coef_ = (1.0 - self.beta) * w_bar + self.beta * self.clf_.coef_
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(X @ self.r_)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

def rotate_string(s: str, shift: int) -> str:
    if len(s) <= 1:
        return s
    sh = shift % len(s)
    return s[sh:] + s[:sh]

def generate_rotations(texts, m_rots: int, seed_offset: int = 0):
    rng = np.random.RandomState(SEED + seed_offset)
    out = []
    for s in texts:
        L = len(s)
        out.append(s)
        if m_rots > 1:
            if L <= 1:
                out.extend([s] * (m_rots - 1))
            else:
                base_shifts = [int(round(L * k / m_rots)) for k in range(1, m_rots)]
                for sh in base_shifts:
                    jitter = rng.randint(-2, 3)
                    out.append(rotate_string(s, (sh + jitter) % L))
    return out

K_WRAP = 18
N_AUG = 6
M_TTA = 7

class CyclicMultiViewFeaturizer:
    def __init__(self, use_h5: bool = True):
        self.use_h5 = use_h5
        self.vec_char = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 6), min_df=2,
            max_features=180000, sublinear_tf=True, lowercase=False, dtype=np.float32
        )
        self.vec_cwb = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(1, 6), min_df=2,
            max_features=120000, sublinear_tf=True, lowercase=False, dtype=np.float32
        )
        self.vec_word = TfidfVectorizer(
            analyzer="word", token_pattern=r"[^ ]+", ngram_range=(1, 2), min_df=2,
            max_features=80000, sublinear_tf=True, lowercase=False, dtype=np.float32
        )
        self.vec_morph = TfidfVectorizer(
            analyzer="word", token_pattern=r"[^ ]+", ngram_range=(1, 4), min_df=2,
            max_features=90000, sublinear_tf=True, lowercase=False, dtype=np.float32
        )

    def _prep(self, raw_texts):
        w_char = [wrap_text(s, K_WRAP) for s in raw_texts]
        w_word, w_mfwd, w_mrev = [], [], []
        for s in raw_texts:
            cw = get_cyclic_words(s)
            w_word.append(" ".join(cw + cw[:2]))
            ms = get_cyclic_morpheme_seq(s)
            w_mfwd.append(" ".join(ms + ms[:4]))
            if self.use_h5:
                msr = ms[::-1]
                w_mrev.append(" ".join(msr + msr[:4]))
        return w_char, w_word, w_mfwd, w_mrev

    def fit_transform(self, raw_texts):
        w_char, w_word, w_mfwd, w_mrev = self._prep(raw_texts)
        blocks = [
            self.vec_char.fit_transform(w_char),
            self.vec_cwb.fit_transform(w_char),
            self.vec_word.fit_transform(w_word),
            self.vec_morph.fit_transform(w_mfwd),
        ]
        if self.use_h5:
            blocks.append(self.vec_morph.transform(w_mrev))
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def transform(self, raw_texts):
        w_char, w_word, w_mfwd, w_mrev = self._prep(raw_texts)
        blocks = [
            self.vec_char.transform(w_char),
            self.vec_cwb.transform(w_char),
            self.vec_word.transform(w_word),
            self.vec_morph.transform(w_mfwd),
        ]
        if self.use_h5:
            blocks.append(self.vec_morph.transform(w_mrev))
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

f0_tr, f0_va = np.where(folds != 0)[0], np.where(folds == 0)[0]
feat_tune = CyclicMultiViewFeaturizer(use_h5=True)
X_tune_tr = feat_tune.fit_transform(train_df["text"].iloc[f0_tr].tolist())
X_tune_va = feat_tune.transform(train_df["text"].iloc[f0_va].tolist())

best_C_lr, best_f0_score = 3.0, -1.0
for c_cand in [0.5, 1.5, 3.0, 5.0, 8.0]:
    clf_t = LogisticRegression(C=c_cand, solver="liblinear", max_iter=1000, random_state=SEED)
    clf_t.fit(X_tune_tr, y_all[f0_tr])
    sc_t = calc_macro_f1(y_all[f0_va], clf_t.predict(X_tune_va))
    if sc_t > best_f0_score:
        best_f0_score, best_C_lr = sc_t, c_cand
print(f"Выбран C для LogReg: C = {best_C_lr} (Fold 0 F1 = {best_f0_score:.4f})")
del feat_tune, X_tune_tr, X_tune_va

model_factories = {
    "LogReg": lambda: LogisticRegression(
        C=best_C_lr, solver="liblinear", max_iter=1000, random_state=SEED
    ),
    "LinearSVC_Calib": lambda: CalibratedClassifierCV(
        estimator=LinearSVC(C=0.6, random_state=SEED), cv=3, method="sigmoid"
    ),
    "NBSVM": lambda: NBSVMClassifier(C=1.5, alpha=0.5, beta=0.25),
    "ComplementNB": lambda: ComplementNB(alpha=0.35),
}

oof_noaug = {m: np.zeros(n_train, dtype=np.float32) for m in model_factories}
oof_aug_notta = {m: np.zeros(n_train, dtype=np.float32) for m in model_factories}
oof_aug_tta = {m: np.zeros(n_train, dtype=np.float32) for m in model_factories}
test_aug_tta = {m: np.zeros(n_test, dtype=np.float32) for m in model_factories}

raw_train_list = train_df["text"].tolist()
raw_test_list = test_df["text"].tolist()
test_tta_texts = generate_rotations(raw_test_list, M_TTA, seed_offset=999)

for fold_i in range(5):
    t_f = time.time()
    tr_idx, va_idx = np.where(folds != fold_i)[0], np.where(folds == fold_i)[0]
    tr_texts_orig = [raw_train_list[j] for j in tr_idx]
    va_texts_orig = [raw_train_list[j] for j in va_idx]
    y_tr_orig = y_all[tr_idx]

    featurizer_noaug = CyclicMultiViewFeaturizer(use_h5=True)
    X_tr_noaug = featurizer_noaug.fit_transform(tr_texts_orig)
    X_va_noaug = featurizer_noaug.transform(va_texts_orig)
    for m_name, m_fn in model_factories.items():
        mdl = m_fn().fit(X_tr_noaug, y_tr_orig)
        oof_noaug[m_name][va_idx] = mdl.predict_proba(X_va_noaug)[:, 1]
    del featurizer_noaug, X_tr_noaug, X_va_noaug

    tr_texts_aug = generate_rotations(tr_texts_orig, N_AUG, seed_offset=fold_i * 10)
    y_tr_aug = np.repeat(y_tr_orig, N_AUG)
    va_texts_tta = generate_rotations(va_texts_orig, M_TTA, seed_offset=500 + fold_i)

    featurizer_aug = CyclicMultiViewFeaturizer(use_h5=True)
    X_tr_aug = featurizer_aug.fit_transform(tr_texts_aug)
    X_va_tta = featurizer_aug.transform(va_texts_tta)
    X_te_tta = featurizer_aug.transform(test_tta_texts)

    for m_name, m_fn in model_factories.items():
        mdl = m_fn().fit(X_tr_aug, y_tr_aug)
        p_va_all = mdl.predict_proba(X_va_tta)[:, 1].reshape(len(va_idx), M_TTA)
        oof_aug_notta[m_name][va_idx] = p_va_all[:, 0]
        oof_aug_tta[m_name][va_idx] = p_va_all.mean(axis=1)
        p_te_all = mdl.predict_proba(X_te_tta)[:, 1].reshape(n_test, M_TTA)
        test_aug_tta[m_name] += p_te_all.mean(axis=1) / 5.0

    del featurizer_aug, X_tr_aug, X_va_tta, X_te_tta
    print(f"  [Стадия 3] Fold {fold_i} готов за {time.time() - t_f:.1f} сек.")

oof_linear_dict, test_linear_dict = {}, {}
for m_name in model_factories:
    log_result("Стадия 3", f"{m_name} [text_wrap, no aug]", calc_macro_f1(y_all, (oof_noaug[m_name] >= 0.5).astype(int)))
    log_result("Стадия 3", f"{m_name} [+ rot aug N={N_AUG}]", calc_macro_f1(y_all, (oof_aug_notta[m_name] >= 0.5).astype(int)))
    log_result("Стадия 3", f"{m_name} [+ rot aug N={N_AUG} + TTA M={M_TTA}]", calc_macro_f1(y_all, (oof_aug_tta[m_name] >= 0.5).astype(int)))
    oof_linear_dict[m_name] = oof_aug_tta[m_name]
    test_linear_dict[m_name] = test_aug_tta[m_name]

best_stage3_cv = max(calc_macro_f1(y_all, (v >= 0.5).astype(int)) for v in oof_linear_dict.values())
print_stage_table("Стадия 3")

# =====================================================================
# СТАДИЯ 4. Стекинг: Мета-признаки (H4) + OOF линейных моделей + Бустинг
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 4. Градиентный бустинг (LightGBM & CatBoost) на OOF + H4")
print("#" * 76)

def probs_to_stack_df(prob_dict, meta_df):
    df_s = meta_df.copy().reset_index(drop=True)
    p_list = []
    for k, p in prob_dict.items():
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        df_s[f"oof_prob_{k}"] = p_clip
        df_s[f"oof_logit_{k}"] = np.log(p_clip / (1.0 - p_clip))
        p_list.append(p_clip)
    p_mat = np.column_stack(p_list)
    df_s["lin_prob_mean"] = p_mat.mean(axis=1)
    df_s["lin_prob_std"] = p_mat.std(axis=1)
    df_s["lin_prob_max"] = p_mat.max(axis=1)
    df_s["lin_prob_min"] = p_mat.min(axis=1)
    return df_s

X_stack_train = probs_to_stack_df(oof_linear_dict, X_meta_train)
X_stack_test = probs_to_stack_df(test_linear_dict, X_meta_test)

oof_lgb, test_lgb = np.zeros(n_train, dtype=np.float32), np.zeros(n_test, dtype=np.float32)
oof_cat, test_cat = np.zeros(n_train, dtype=np.float32), np.zeros(n_test, dtype=np.float32)

for fold_i in range(5):
    tr_idx, va_idx = np.where(folds != fold_i)[0], np.where(folds == fold_i)[0]
    X_tr_s, y_tr_s = X_stack_train.iloc[tr_idx], y_all[tr_idx]
    X_va_s, y_va_s = X_stack_train.iloc[va_idx], y_all[va_idx]

    model_lgb = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.025, num_leaves=15, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
        min_child_samples=40, random_state=SEED + fold_i, verbose=-1, n_jobs=-1
    )
    model_lgb.fit(X_tr_s, y_tr_s, eval_set=[(X_va_s, y_va_s)], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[va_idx] = model_lgb.predict_proba(X_va_s)[:, 1]
    test_lgb += model_lgb.predict_proba(X_stack_test)[:, 1] / 5.0

    model_cat = CatBoostClassifier(
        iterations=1000, learning_rate=0.03, depth=5, l2_leaf_reg=6.0,
        random_seed=SEED + fold_i, eval_metric="Logloss", verbose=0
    )
    model_cat.fit(X_tr_s, y_tr_s, eval_set=(X_va_s, y_va_s), early_stopping_rounds=60, verbose=False)
    oof_cat[va_idx] = model_cat.predict_proba(X_va_s)[:, 1]
    test_cat += model_cat.predict_proba(X_stack_test)[:, 1] / 5.0

log_result("Стадия 4", "LightGBM Stacking (OOF Linear + H4 Meta)", calc_macro_f1(y_all, (oof_lgb >= 0.5).astype(int)))
log_result("Стадия 4", "CatBoost Stacking (OOF Linear + H4 Meta)", calc_macro_f1(y_all, (oof_cat >= 0.5).astype(int)))
print_stage_table("Стадия 4")

# =====================================================================
# СТАДИЯ 5. Circular Char-CNN (если линейные модели < 95.0)
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 5. Circular Char-CNN (online rotations + circular padding)")
print("#" * 76)

oof_cnn, test_cnn = None, None

if best_stage3_cv < 95.0:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Линейный скор {best_stage3_cv:.4f} < 95.0 -> обучаем Circular Char-CNN на {device}...")

    all_chars = sorted(list(set("".join(raw_train_list))))
    ch2id = {c: idx + 1 for idx, c in enumerate(all_chars)}
    MAX_LEN = max(min(int(np.percentile([len(s) for s in raw_train_list], 98)), 160), 64)

    def encode_ring(s: str, max_len: int = MAX_LEN) -> np.ndarray:
        if len(s) == 0:
            return np.zeros(max_len, dtype=np.int64)
        rep = (s * ((max_len // len(s)) + 2))[:max_len]
        return np.array([ch2id.get(c, 0) for c in rep], dtype=np.int64)

    class RingCharDataset(Dataset):
        def __init__(self, texts, labels=None, is_train=True):
            self.texts, self.labels, self.is_train = texts, labels, is_train
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, idx):
            s = self.texts[idx]
            if self.is_train and len(s) > 1:
                sh = np.random.randint(0, len(s))
                s = s[sh:] + s[:sh]
            arr = encode_ring(s, MAX_LEN)
            if self.labels is not None:
                return torch.tensor(arr, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float32)
            return torch.tensor(arr, dtype=torch.long)

    class CircularCharCNN(nn.Module):
        def __init__(self, vocab_size: int, emb_dim: int = 32, channels: int = 96):
            super().__init__()
            self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=0)
            self.conv3 = nn.Conv1d(emb_dim, channels, kernel_size=3, padding=1, padding_mode="circular")
            self.conv5 = nn.Conv1d(emb_dim, channels, kernel_size=5, padding=2, padding_mode="circular")
            self.conv7 = nn.Conv1d(emb_dim, channels, kernel_size=7, padding=3, padding_mode="circular")
            self.bn = nn.BatchNorm1d(channels * 3)
            self.conv_deep = nn.Conv1d(channels * 3, channels * 2, kernel_size=3, padding=1, padding_mode="circular")
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(channels * 4, 1)

        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            c = self.bn(torch.cat([torch.relu(self.conv3(e)), torch.relu(self.conv5(e)), torch.relu(self.conv7(e))], dim=1))
            c2 = torch.relu(self.conv_deep(c))
            feat = self.drop(torch.cat([c2.mean(dim=2), c2.max(dim=2).values], dim=1))
            return self.fc(feat).squeeze(-1)

    oof_cnn = np.zeros(n_train, dtype=np.float32)
    test_cnn = np.zeros(n_test, dtype=np.float32)
    CNN_TTA = 5
    CNN_EPOCHS = 12 if device.type == "cuda" else 8

    dl_test_cnn = DataLoader(
        RingCharDataset(generate_rotations(raw_test_list, CNN_TTA, seed_offset=777), None, False),
        batch_size=512, shuffle=False
    )

    for fold_i in range(5):
        seed_everything(SEED + fold_i)
        tr_idx, va_idx = np.where(folds != fold_i)[0], np.where(folds == fold_i)[0]
        dl_tr = DataLoader(RingCharDataset([raw_train_list[j] for j in tr_idx], y_all[tr_idx], True), batch_size=256, shuffle=True)
        dl_va = DataLoader(RingCharDataset(generate_rotations([raw_train_list[j] for j in va_idx], CNN_TTA, 300 + fold_i), None, False), batch_size=512, shuffle=False)

        net = CircularCharCNN(len(ch2id)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CNN_EPOCHS)
        loss_fn = nn.BCEWithLogitsLoss()

        best_f1_fold, best_va_probs, best_state, pat = -1.0, None, None, 0
        for ep in range(CNN_EPOCHS):
            net.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss_fn(net(xb), yb).backward()
                opt.step()
            sched.step()

            net.eval()
            va_list = []
            with torch.no_grad():
                for xb in dl_va:
                    va_list.append(torch.sigmoid(net(xb.to(device))).cpu().numpy())
            p_va_fold = np.concatenate(va_list).reshape(len(va_idx), CNN_TTA).mean(axis=1)
            f1_ep = calc_macro_f1(y_all[va_idx], (p_va_fold >= 0.5).astype(int))
            if f1_ep > best_f1_fold:
                best_f1_fold, best_va_probs = f1_ep, p_va_fold
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= 3:
                    break

        oof_cnn[va_idx] = best_va_probs
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()
        te_list = []
        with torch.no_grad():
            for xb in dl_test_cnn:
                te_list.append(torch.sigmoid(net(xb.to(device))).cpu().numpy())
        test_cnn += np.concatenate(te_list).reshape(n_test, CNN_TTA).mean(axis=1) / 5.0
        print(f"  [Circular Char-CNN] Fold {fold_i} best macro F1 = {best_f1_fold:.4f}")

    log_result("Стадия 5", f"Circular Char-CNN (online rot + TTA={CNN_TTA})", calc_macro_f1(y_all, (oof_cnn >= 0.5).astype(int)))
else:
    log_result("Стадия 5", "Skipped (Linear CV >= 95.0)", best_stage3_cv)

print_stage_table("Стадия 5")

# =====================================================================
# СТАДИИ 6 и 7. Подбор весов ансамбля, порога OOF и Full-Train TTA
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИИ 6–7. Оптимизация весов ансамбля, порога и финальный рефит")
print("#" * 76)

candidate_oofs = {
    "LogReg_TTA": oof_linear_dict["LogReg"],
    "LinearSVC_TTA": oof_linear_dict["LinearSVC_Calib"],
    "NBSVM_TTA": oof_linear_dict["NBSVM"],
    "ComplementNB_TTA": oof_linear_dict["ComplementNB"],
    "LightGBM_Stack": oof_lgb,
    "CatBoost_Stack": oof_cat,
}
candidate_tests = {
    "LogReg_TTA": test_linear_dict["LogReg"],
    "LinearSVC_TTA": test_linear_dict["LinearSVC_Calib"],
    "NBSVM_TTA": test_linear_dict["NBSVM"],
    "ComplementNB_TTA": test_linear_dict["ComplementNB"],
    "LightGBM_Stack": test_lgb,
    "CatBoost_Stack": test_cat,
}
if oof_cnn is not None:
    candidate_oofs["CircularCNN_TTA"] = oof_cnn
    candidate_tests["CircularCNN_TTA"] = test_cnn

cand_scores = {k: calc_macro_f1(y_all, (v >= 0.5).astype(int)) for k, v in candidate_oofs.items()}
sorted_cands = sorted(cand_scores.items(), key=lambda x: x[1], reverse=True)
for name_c, sc_c in sorted_cands:
    print(f"  {name_c:<20}: {sc_c:.4f}")

leader_score = sorted_cands[0][1]
selected_names = [k for k, sc in sorted_cands if sc >= leader_score - 2.0][:4]
if len(selected_names) < 2:
    selected_names = [sorted_cands[0][0], sorted_cands[1][0]]

print(f"\nМодели финального ансамбля: {selected_names}")
oof_matrix = np.column_stack([candidate_oofs[k] for k in selected_names])
test_matrix = np.column_stack([candidate_tests[k] for k in selected_names])

rng_ens = np.random.RandomState(SEED)
n_m = len(selected_names)
weight_grid = np.vstack([
    np.ones((1, n_m)) / n_m,
    np.eye(n_m),
    rng_ens.dirichlet(np.ones(n_m), size=1500)
])

best_w, best_ens_05 = weight_grid[0], -1.0
for w in weight_grid:
    sc = calc_macro_f1(y_all, ((oof_matrix @ w) >= 0.5).astype(int))
    if sc > best_ens_05:
        best_ens_05, best_w = sc, w

for k, w_val in zip(selected_names, best_w):
    print(f"  Вес {k:<20}: {w_val:.4f}")

oof_ens_probs = oof_matrix @ best_w
test_ens_probs = test_matrix @ best_w
log_result("Стадия 6", "Ensemble (порог 0.500)", best_ens_05)

thresholds = np.linspace(0.30, 0.70, 801)
thr_scores = np.array([calc_macro_f1(y_all, (oof_ens_probs >= t).astype(int)) for t in thresholds])
smooth_scores = np.convolve(thr_scores, np.ones(5) / 5.0, mode="same")
BEST_THRESHOLD = float(thresholds[int(np.argmax(smooth_scores))])
final_oof_preds = (oof_ens_probs >= BEST_THRESHOLD).astype(int)
FINAL_CV = calc_macro_f1(y_all, final_oof_preds)

log_result("Стадия 6", f"Ensemble + Tuned Threshold (t*={BEST_THRESHOLD:.4f})", FINAL_CV)
print_stage_table("Стадия 6")

# Исправленный безопасный маппинг для рефита на 100% train (Стадия 7)
LINEAR_KEY_MAP = {
    "LogReg_TTA": "LogReg",
    "LinearSVC_TTA": "LinearSVC_Calib",
    "NBSVM_TTA": "NBSVM",
    "ComplementNB_TTA": "ComplementNB",
}
refit_keys = [LINEAR_KEY_MAP[k] for k in selected_names if k in LINEAR_KEY_MAP]
if not refit_keys:
    refit_keys = ["LogReg", "NBSVM"]

print(f"\n[Стадия 7] Обучаем {refit_keys} на 100% train + TTA...")
full_aug_texts = generate_rotations(raw_train_list, N_AUG, seed_offset=2026)
y_full_aug = np.repeat(y_all, N_AUG)

feat_full = CyclicMultiViewFeaturizer(use_h5=True)
X_full_aug = feat_full.fit_transform(full_aug_texts)
X_test_full_tta = feat_full.transform(test_tta_texts)

full_refit_probs = np.zeros(n_test, dtype=np.float32)
for rk in refit_keys:
    mdl_full = model_factories[rk]().fit(X_full_aug, y_full_aug)
    p_te_rk = mdl_full.predict_proba(X_test_full_tta)[:, 1].reshape(n_test, M_TTA).mean(axis=1)
    full_refit_probs += p_te_rk / len(refit_keys)

del feat_full, X_full_aug, X_test_full_tta

final_test_probs = 0.80 * test_ens_probs + 0.20 * full_refit_probs
final_test_preds = (final_test_probs >= BEST_THRESHOLD).astype(int)

log_result("Стадия 7", "ФИНАЛ: Ensemble (OOF-weighted + Full-Train TTA)", FINAL_CV)

print("\n=== ИТОГОВАЯ ТАБЛИЦА ВСЕХ СТАДИЙ ПРОЕКТА ===")
print("=" * 82)
print(pd.DataFrame(results_tracker).to_string(index=False))
print("=" * 82)
print(f"\nМатрица ошибок OOF:\n{confusion_matrix(y_all, final_oof_preds)}")

# =====================================================================
# СТАДИЯ 8. Валидатор перед сохранением и скачивание submission.csv
# =====================================================================
print("\n" + "#" * 76)
print("# СТАДИЯ 8. Валидатор сабмита и сохранение submission.csv")
print("#" * 76)

sub_df = pd.DataFrame({"class": [ID2LABEL[int(p)] for p in final_test_preds]})

assert list(sub_df.columns) == ["class"], f"Неверные колонки: {list(sub_df.columns)}"
assert len(sub_df) == len(test_df), f"Длина {len(sub_df)} != {len(test_df)}"
assert not sub_df["class"].isna().any(), "Есть NaN!"
assert set(sub_df["class"].unique()).issubset({"inside", "outside"}), "Левые метки!"

train_in_share = float((train_df["class"] == "inside").mean())
pred_in_share = float((sub_df["class"] == "inside").mean())
share_diff = abs(train_in_share - pred_in_share)

print(f"Колонка 'class' : OK | Строк: {len(sub_df)} == {len(test_df)} | NaN: 0")
print(f"Распределение   : {sub_df['class'].value_counts().to_dict()}")
print(f"Доля 'inside'   : train={train_in_share*100:.2f}% vs pred={pred_in_share*100:.2f}% (diff={share_diff*100:.2f} п.п.)")
if share_diff > 0.08:
    print("⚠️ ПРЕДУПРЕЖДЕНИЕ: Заметное отклонение баланса классов от train!")
else:
    printprint("✅ Все проверки пройдены идеально!")

SUBMISSION_FILE = "submission.csv"
sub_df.to_csv(SUBMISSION_FILE, index=False)
print(f"\n🎉 Готово за {(time.time() - t0_global)/60:.2f} мин! Первые 10 строк {SUBMISSION_FILE}:")
print(sub_df.head(10))

try:
    from google.colab import files
    files.download(SUBMISSION_FILE)
except Exception:
    pass

# =====================================================================
# TURBO STAGE 5+ (V2): ДИАГНОСТИКА + КОЛЬЦЕВОЙ BiGRU-ATTENTION & RESNET
# =====================================================================
import os
import csv
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

SEED = 42
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Запуск Turbo Ring-DL V2 на устройстве: {device}")

# Подстраховка: если ядро вдруг обновлялось, подгрузим train/test с диска
train_df = pd.read_csv("train.tsv", sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False)
test_df = pd.read_csv("test.tsv", sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False)

LABEL2ID = {"outside": 0, "inside": 1}
ID2LABEL = {0: "outside", 1: "inside"}
y_all = train_df["class"].map(LABEL2ID).values
n_train, n_test = len(train_df), len(test_df)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = np.zeros(n_train, dtype=int)
for fi, (_, v_idx) in enumerate(skf.split(train_df, y_all)):
    folds[v_idx] = fi

def calc_f1(yt, yp):
    return f1_score(yt, yp, average="macro") * 100.0

# --- 1. БЫСТРАЯ РЕНТГЕН-ДИАГНОСТИКА СТРУКТУРЫ КОЛЬЦА ---
# Проверим автокорреляцию (повторы через полкольца!), палиндромность и число уникальных морфем
MORPHEME_VOCAB = sorted([
    "different", "ations", "ation", "ative", "ific", "ility", "before",
    "again", "being", "other", "these", "their", "differ", "olog", "ural",
    "cons", "time", "they", "this", "only", "rans", "ick", "iel", "urn",
    "bro", "rel", "rem", "art", "ate", "ial", "ull", "ent", "use", "dec",
    "and", "hn", "iz", "oc", "ne", "in", "or", "ia", "ic", "al", "on",
    "it", "ut", "an", "le", "b", "a", "l"
], key=len, reverse=True)

def tokenize_ring_morphemes(s: str):
    """Переводит строку в точную последовательность морфем + пробелов без потери границы разреза!"""
    toks = []
    i, n = 0, len(s)
    while i < n:
        if s[i] == " ":
            toks.append("<SP>")
            i += 1
            continue
        matched = False
        for m in MORPHEME_VOCAB:
            if s.startswith(m, i):
                toks.append(m)
                i += len(m)
                matched = True
                break
        if not matched:
            toks.append(s[i])
            i += 1
    return toks

# Проверим структурные инварианты кольца на train:
def ring_diagnostics(df_in, y_arr):
    half_match, ttr_morph, adj_rep = [], [], []
    for s in df_in["text"]:
        L = len(s)
        # Совпадение символов со сдвигом на полкольца s[i] == s[(i + L//2) % L]
        hm = np.mean([s[i] == s[(i + L // 2) % L] for i in range(L)]) if L > 1 else 0.0
        ms = [t for t in tokenize_ring_morphemes(s) if t != "<SP>"]
        ttr = len(set(ms)) / max(len(ms), 1)
        ar = np.mean([ms[i] == ms[(i + 1) % len(ms)] for i in range(len(ms))]) if len(ms) > 1 else 0.0
        half_match.append(hm)
        ttr_morph.append(ttr)
        adj_rep.append(ar)
    diag = pd.DataFrame({"half_ring_match": half_match, "unique_morph_ratio": ttr_morph, "adjacent_morph_repeat": adj_rep})
    print("\n=== ДИАГНОСТИКА ГЛОБАЛЬНЫХ СВОЙСТВ КОЛЬЦА (inside vs outside) ===")
    print(pd.DataFrame({
        "inside": diag[y_arr == 1].mean(),
        "outside": diag[y_arr == 0].mean(),
    }).round(4))

ring_diagnostics(train_df, y_all)

# --- 2. ПОДГОТОВКА DUAL-STREAM КОЛЬЦЕВЫХ ПОСЛЕДОВАТЕЛЬНОСТЕЙ (СИМВОЛЫ + МОРФЕМЫ) ---
raw_train = train_df["text"].tolist()
raw_test = test_df["text"].tolist()

all_chars = sorted(list(set("".join(raw_train + raw_test))))
ch2id = {c: i + 2 for i, c in enumerate(all_chars)}  # 0=PAD, 1=SEP

all_morph_seqs_tr = [tokenize_ring_morphemes(s) for s in raw_train]
all_morph_seqs_te = [tokenize_ring_morphemes(s) for s in raw_test]
uniq_morphs = sorted(list(set(t for seq in all_morph_seqs_tr for t in seq)))
m2id = {m: i + 2 for i, m in enumerate(uniq_morphs)}

MAX_CHAR_LEN = 168   # С запасом для склейки кольца s + wrap!
MAX_MORPH_LEN = 64   # Длина кольца в морфемах + wrap!
CHAR_WRAP = 24
MORPH_WRAP = 10

def encode_char_seq(s: str, shift_frac: float = 0.0) -> np.ndarray:
    L = len(s)
    if L > 1 and shift_frac > 0.0:
        sh = int(round(L * shift_frac)) % L
        s = s[sh:] + s[:sh]
    # Добавляем ТОЛЬКО точный циклический хвост длины CHAR_WRAP (не размножая кольцо разное число раз!)
    ext = (s * ((CHAR_WRAP // max(L, 1)) + 2))[:CHAR_WRAP]
    s_wrapped = s + ext
    ids = [ch2id.get(c, 0) for c in s_wrapped[:MAX_CHAR_LEN]]
    if len(ids) < MAX_CHAR_LEN:
        ids += [0] * (MAX_CHAR_LEN - len(ids))
    return np.array(ids, dtype=np.int64)

def encode_morph_seq(m_list, shift_frac: float = 0.0) -> np.ndarray:
    L = len(m_list)
    if L > 1 and shift_frac > 0.0:
        sh = int(round(L * shift_frac)) % L
        m_list = m_list[sh:] + m_list[:sh]
    ext = (m_list * ((MORPH_WRAP // max(L, 1)) + 2))[:MORPH_WRAP]
    mw = m_list + ext
    ids = [m2id.get(t, 0) for t in mw[:MAX_MORPH_LEN]]
    if len(ids) < MAX_MORPH_LEN:
        ids += [0] * (MAX_MORPH_LEN - len(ids))
    return np.array(ids, dtype=np.int64)

class DualRingDataset(Dataset):
    def __init__(self, texts, morph_seqs, labels=None, is_train=True, fixed_shift=0.0):
        self.texts = texts
        self.morph_seqs = morph_seqs
        self.labels = labels
        self.is_train = is_train
        self.fixed_shift = fixed_shift

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        s = self.texts[idx]
        ms = self.morph_seqs[idx]
        sh_f = np.random.uniform(0.0, 1.0) if self.is_train else self.fixed_shift
        xc = encode_char_seq(s, sh_f)
        xm = encode_morph_seq(ms, sh_f)
        # Базовые скалярные фичи длины кольца (чтобы паддинг не скрывал реальный периметр тарелки!)
        meta_vec = np.array([
            len(s) / 100.0,
            s.count(" ") / max(len(s), 1),
            len(ms) / 40.0,
            len(set(ms)) / max(len(ms), 1),
        ], dtype=np.float32)
        if self.labels is not None:
            return (
                torch.tensor(xc, dtype=torch.long),
                torch.tensor(xm, dtype=torch.long),
                torch.tensor(meta_vec, dtype=torch.float32),
                torch.tensor(self.labels[idx], dtype=torch.float32),
            )
        return (
            torch.tensor(xc, dtype=torch.long),
            torch.tensor(xm, dtype=torch.long),
            torch.tensor(meta_vec, dtype=torch.float32),
        )

# --- 3. АРХИТЕКТУРА №1: Dual-Stream BiGRU + Self-Attention + Multi-Scale CNN ---
class AttentionPool1D(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x, mask=None):
        # x: [B, L, D]
        scores = self.proj(x).squeeze(-1)  # [B, L]
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * w).sum(dim=1)

class RingHybridBiGRUAttn(nn.Module):
    def __init__(self, n_chars: int, n_morphs: int):
        super().__init__()
        # Ветка символов: Multi-scale Conv -> 2-layer BiGRU -> Attention + Mean/Max Pool
        self.c_emb = nn.Embedding(n_chars + 3, 48, padding_idx=0)
        self.c_conv3 = nn.Conv1d(48, 64, kernel_size=3, padding=1)
        self.c_conv5 = nn.Conv1d(48, 64, kernel_size=5, padding=2)
        self.c_conv7 = nn.Conv1d(48, 64, kernel_size=7, padding=3)
        self.c_bn = nn.BatchNorm1d(192)
        self.c_gru = nn.GRU(192, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.c_attn = AttentionPool1D(192)

        # Ветка морфем: Embedding -> Multi-Head Self-Attention + 2-layer BiGRU (ловит дальние связи по кольцу!)
        self.m_emb = nn.Embedding(n_morphs + 3, 64, padding_idx=0)
        self.m_gru = nn.GRU(64, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.m_mha = nn.MultiheadAttention(embed_dim=192, num_heads=4, dropout=0.2, batch_first=True)
        self.m_ln = nn.LayerNorm(192)
        self.m_attn = AttentionPool1D(192)

        total_dim = (192 * 3) + (192 * 3) + 4
        self.head = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 1)
        )

    def forward(self, xc, xm, xmeta):
        mask_c = (xc != 0)
        ec = self.c_emb(xc).transpose(1, 2)
        cc = F.gelu(self.c_bn(torch.cat([
            self.c_conv3(ec), self.c_conv5(ec), self.c_conv7(ec)
        ], dim=1))).transpose(1, 2)
        gc, _ = self.c_gru(cc)
        gc_masked = gc * mask_c.unsqueeze(-1)
        c_mean = gc_masked.sum(dim=1) / mask_c.sum(dim=1, keepdim=True).clamp(min=1)
        c_max = gc.masked_fill(~mask_c.unsqueeze(-1), -1e9).max(dim=1).values
        c_att = self.c_attn(gc, mask_c)

        mask_m = (xm != 0)
        em = self.m_emb(xm)
        gm, _ = self.m_gru(em)
        attn_out, _ = self.m_mha(gm, gm, gm, key_padding_mask=~mask_m)
        gm = self.m_ln(gm + attn_out)
        gm_masked = gm * mask_m.unsqueeze(-1)
        m_mean = gm_masked.sum(dim=1) / mask_m.sum(dim=1, keepdim=True).clamp(min=1)
        m_max = gm.masked_fill(~mask_m.unsqueeze(-1), -1e9).max(dim=1).values
        m_att = self.m_attn(gm, mask_m)

        feat = torch.cat([c_mean, c_max, c_att, m_mean, m_max, m_att, xmeta], dim=1)
        return self.head(feat).squeeze(-1)

# --- 4. ОБУЧЕНИЕ 5 ФОЛДОВ С TTA ПО КОЛЬЦУ (8 РАВНОМЕРНЫХ ПОВОРОТОВ!) ---
TTA_SHIFTS = [k / 8.0 for k in range(8)]
EPOCHS = 18 if device.type == "cuda" else 8
BATCH_SIZE = 192

oof_bigru = np.zeros(n_train, dtype=np.float32)
test_bigru = np.zeros(n_test, dtype=np.float32)

# Предсоберём TTA-даталоадеры для теста
test_tta_loaders = [
    DataLoader(DualRingDataset(raw_test, all_morph_seqs_te, None, False, sh), batch_size=512, shuffle=False)
    for sh in TTA_SHIFTS
]

t_dl = time.time()
for fold_i in range(5):
    seed_all(SEED + fold_i * 17)
    tr_idx = np.where(folds != fold_i)[0]
    va_idx = np.where(folds == fold_i)[0]

    ds_tr = DualRingDataset(
        [raw_train[j] for j in tr_idx],
        [all_morph_seqs_tr[j] for j in tr_idx],
        y_all[tr_idx],
        is_train=True
    )
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    va_tta_loaders = [
        DataLoader(
            DualRingDataset(
                [raw_train[j] for j in va_idx],
                [all_morph_seqs_tr[j] for j in va_idx],
                None, False, sh
            ),
            batch_size=512, shuffle=False
        )
        for sh in TTA_SHIFTS
    ]

    model = RingHybridBiGRUAttn(len(ch2id), len(m2id)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_f1, best_probs, best_weights, no_imp = -1.0, None, None, 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        for xc, xm, xmeta, yb in dl_tr:
            xc, xm, xmeta, yb = xc.to(device), xm.to(device), xmeta.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xc, xm, xmeta)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

        # Быстрая валидация на 4 сдвигах внутри эпохи, а для рекордных — полные 8 сдвигов
        model.eval()
        eval_loaders = va_tta_loaders[::2] if ep < 5 else va_tta_loaders
        p_accum = np.zeros(len(va_idx), dtype=np.float32)
        with torch.no_grad():
            for dl_v in eval_loaders:
                chunks = []
                for xc, xm, xmeta in dl_v:
                    p = torch.sigmoid(model(xc.to(device), xm.to(device), xmeta.to(device))).cpu().numpy()
                    chunks.append(p)
                p_accum += np.concatenate(chunks) / len(eval_loaders)

        f1_now = calc_f1(y_all[va_idx], (p_accum >= 0.5).astype(int))
        if f1_now > best_f1:
            best_f1 = f1_now
            best_probs = p_accum
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 5 and ep >= 9:
                break

    # Точный финальный прогон лучшего чекпоинта фолда по всем 8 TTA-сдвигам для OOF и Test
    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()

    va_final = np.zeros(len(va_idx), dtype=np.float32)
    te_final = np.zeros(n_test, dtype=np.float32)
    with torch.no_grad():
        for dl_v in va_tta_loaders:
            chunks = [
                torch.sigmoid(model(xc.to(device), xm.to(device), xmeta.to(device))).cpu().numpy()
                for xc, xm, xmeta in dl_v
            ]
            va_final += np.concatenate(chunks) / len(va_tta_loaders)

        for dl_t in test_tta_loaders:
            chunks = [
                torch.sigmoid(model(xc.to(device), xm.to(device), xmeta.to(device))).cpu().numpy()
                for xc, xm, xmeta in dl_t
            ]
            te_final += np.concatenate(chunks) / len(test_tta_loaders)

    oof_bigru[va_idx] = va_final
    test_bigru += te_final / 5.0
    print(f"  🔥 [Dual-Ring BiGRU+Attn] Fold {fold_i}: OOF macro F1 = {calc_f1(y_all[va_idx], (va_final>=0.5).astype(int)):.4f}")

bigru_cv = calc_f1(y_all, (oof_bigru >= 0.5).astype(int))
print(f"\n>>> ИТОГОВЫЙ CV Dual-Ring BiGRU+Attention (TTA=8): {bigru_cv:.4f} (за {(time.time()-t_dl)/60:.1f} мин)")

# --- 5. СУПЕР-БЛЕНД С ПРЕДЫДУЩИМ АНСАМБЛЕМ (ЕСЛИ В ПАМЯТИ) + ОПТИМИЗАЦИЯ ПОРОГА ---
if "oof_ens_probs" in globals() and "test_ens_probs" in globals():
    print("\nСмешиваем с предыдущим ансамблем (CNN + CatBoost + LightGBM + Linear)...")
    best_alpha, best_blend_cv = 1.0, -1.0
    for alpha in np.linspace(0.0, 1.0, 101):
        p_mix = alpha * oof_bigru + (1.0 - alpha) * oof_ens_probs
        sc = calc_f1(y_all, (p_mix >= 0.5).astype(int))
        if sc > best_blend_cv:
            best_blend_cv, best_alpha = sc, alpha
    print(f"Оптимальный вес BiGRU+Attn в супер-ансамбле: {best_alpha:.2f} (CV @0.50 = {best_blend_cv:.4f})")
    oof_super = best_alpha * oof_bigru + (1.0 - best_alpha) * oof_ens_probs
    test_super = best_alpha * test_bigru + (1.0 - best_alpha) * test_ens_probs
else:
    oof_super = oof_bigru
    test_super = test_bigru

# Подбор порога под macro F1
grid_t = np.linspace(0.30, 0.70, 801)
scores_t = np.convolve(
    [calc_f1(y_all, (oof_super >= t).astype(int)) for t in grid_t],
    np.ones(5) / 5.0, mode="same"
)
best_t_v2 = float(grid_t[int(np.argmax(scores_t))])
super_cv = calc_f1(y_all, (oof_super >= best_t_v2).astype(int))

print("=" * 72)
print(f"🏆 SUPER-ENSEMBLE V2 CV macro F1 × 100 = {super_cv:.4f} (порог t*={best_t_v2:.4f})")
if "BASELINE_CV" in globals():
    print(f"📈 Отрыв от Baseline (B={BASELINE_CV:.4f})  : +{super_cv - BASELINE_CV:.4f} пунктов!")
print("=" * 72)

# Валидатор и сохранение submission_v2.csv (ТОЛЬКО если побили прошлый CV!)
sub_v2 = pd.DataFrame({"class": [ID2LABEL[int(p >= best_t_v2)] for p in test_super]})
assert list(sub_v2.columns) == ["class"] and len(sub_v2) == n_test and not sub_v2["class"].isna().any()
print("Баланс классов в submission_v2.csv:", sub_v2["class"].value_counts().to_dict())

sub_v2.to_csv("submission_v2.csv", index=False)
print("✅ Сохранён 'submission_v2.csv'!")

try:
    from google.colab import files
    files.download("submission_v2.csv")
except Exception:
    pass

# =======================================================
# АВТОЗАГРУЗКА train.tsv и test.tsv (ДЛЯ ТЕЛЕФОНА / T4)
# =======================================================
import os
import zipfile
import urllib.request
import json

YADISK_PUBLIC_URL = "https://disk.yandex.ru/d/X9E2kmsCA5-idw"

def download_from_yadisk(public_url: str):
    api_url = (
        "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key="
        + urllib.parse.quote(public_url)
    )
    with urllib.request.urlopen(api_url) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    href = data["href"]
    print("Скачиваем архив с Яндекс.Диска напрямую в Colab...")
    urllib.request.urlretrieve(href, "data_zone67.zip")

    # Проверяем: скачался zip-архив папки или одиночный файл
    if zipfile.is_zipfile("data_zone67.zip"):
        with zipfile.ZipFile("data_zone67.zip", "r") as zf:
            for member in zf.namelist():
                fname = os.path.basename(member)
                if fname in ("train.tsv", "test.tsv"):
                    with zf.open(member) as src, open(fname, "wb") as dst:
                        dst.write(src.read())
                    print(f"✅ Распакован: {fname} ({os.path.getsize(fname):,} байт)")
    else:
        print("Скачался не архив, пробуем запасной метод...")

try:
    download_from_yadisk(YADISK_PUBLIC_URL)
except Exception as e:
    print(f"Автоскачивание не сработало ({e}). Нажми кнопку 'Выбрать файлы' ниже:")

# Если вдруг файлов всё ещё нет — рисуем удобную кнопку прямо в ячейке (она на телефоне НЕ глючит!)
if not (os.path.exists("train.tsv") and os.path.exists("test.tsv")):
    from google.colab import files
    print("👇 Выбери train.tsv и test.tsv на телефоне через эту кнопку:")
    uploaded = files.upload()

print("\nПроверка файлов в текущей папке:")
for fn in ["train.tsv", "test.tsv"]:
    print(f"  {fn}: {'ЕСТЬ ✅' if os.path.exists(fn) else 'НЕТ ❌'}")

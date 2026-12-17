# ==============================================================================
# DSC409 - Seminario de Redes Neuronales | Equipo VII
# Actividad P3: Evaluacion unica en prueba sellada (test.csv) y auditoria v3.0
# Autores: Jose Antonio Contreras Flores y Karla Georgina Olivo Bernal
# ==============================================================================

import os
import time
import json
import hashlib
import warnings
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

CONFIG = {
    "seed_split": 42,
    "seeds_model": [0, 1, 2, 3, 4],
    "hidden_dim": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 300,
    "patience": 15,
    "val_inner_frac": 0.10,
    "threshold": 0.5,
    "bootstrap_B": 2000,
    "practical_margin": 0.02
}

os.makedirs("results_p3", exist_ok=True)
device = torch.device("cpu")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Verificacion de integridad de particiones selladas
with open("data/MANIFEST.json", "r") as f:
    manifest = json.load(f)

hash_test_actual = sha256_file("data/test.csv")
assert hash_test_actual == manifest["test_sha256"], "ALERTA: hash de test.csv alterado."
print(f"[OK] Integridad de test.csv verificada (SHA-256: {hash_test_actual[:16]}...)")

df_train = pd.read_csv("data/train.csv")
df_test = pd.read_csv("data/test.csv")

y_train = (df_train["Target"].str.strip() == "Dropout").astype(int).values
y_test = (df_test["Target"].str.strip() == "Dropout").astype(int).values

NOMINAL_COLS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation"
]
BINARY_COLS = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender",
    "Scholarship holder", "International"
]
NUMERIC_COLS = [
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Age at enrollment", "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP"
]

def mapear_columnas(df, cols_objetivo):
    mapa = {}
    for c_obj in cols_objetivo:
        for c_real in df.columns:
            if c_real.strip().lower() == c_obj.strip().lower():
                mapa[c_obj] = c_real
                break
    return [mapa[c] for c in cols_objetivo]

NOM_R = mapear_columnas(df_train, NOMINAL_COLS)
BIN_R = mapear_columnas(df_train, BINARY_COLS)
NUM_R = mapear_columnas(df_train, NUMERIC_COLS)

preprocesador = ColumnTransformer([
    ("num", StandardScaler(), NUM_R),
    ("nom", OneHotEncoder(min_frequency=10, handle_unknown="ignore", sparse_output=False), NOM_R),
    ("bin", "passthrough", BIN_R)
])
X_tr = preprocesador.fit_transform(df_train).astype(np.float32)
X_te = preprocesador.transform(df_test).astype(np.float32)

# 2. Modelo MLP (PyTorch)
class MLPDesercion(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, dropout_p=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

def evaluar_mlp_test(pos_weight_val, dropout_p, nombre):
    regs = []
    probs_all = []
    for s in CONFIG["seeds_model"]:
        torch.manual_seed(s)
        np.random.seed(s)
        X_t, X_es, y_t, y_es = train_test_split(
            X_tr, y_train, test_size=CONFIG["val_inner_frac"], stratify=y_train, random_state=s
        )
        loader = DataLoader(
            TensorDataset(torch.tensor(X_t), torch.tensor(y_t, dtype=torch.float32)),
            batch_size=CONFIG["batch_size"], shuffle=True
        )
        model = MLPDesercion(X_tr.shape[1], CONFIG["hidden_dim"], dropout_p).to(device)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
        opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])

        best_loss, best_w, no_imp = float("inf"), None, 0
        t0 = time.perf_counter()
        for _ in range(CONFIG["max_epochs"]):
            model.train()
            for bx, by in loader:
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                es_loss = crit(model(torch.tensor(X_es)), torch.tensor(y_es, dtype=torch.float32)).item()
            if es_loss < best_loss - 1e-5:
                best_loss, no_imp = es_loss, 0
                best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= CONFIG["patience"]:
                    break
        elapsed = time.perf_counter() - t0
        model.load_state_dict(best_w)
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.tensor(X_te))).cpu().numpy()
        preds = (probs >= CONFIG["threshold"]).astype(int)
        probs_all.append(probs)
        regs.append({
            "modelo": nombre, "seed": s, "time_sec": elapsed,
            "f1": f1_score(y_test, preds), "recall": recall_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "pr_auc": average_precision_score(y_test, probs),
            "bal_acc": balanced_accuracy_score(y_test, preds),
            "fn": int(((y_test == 1) & (preds == 0)).sum()),
            "fp": int(((y_test == 0) & (preds == 1)).sum())
        })
    return regs, np.mean(probs_all, axis=0)

# 3. Modelo GBDT (Scikit-Learn) sobre las mismas 5 semillas
def evaluar_gbdt_test():
    regs, probs_all = [], []
    for s in CONFIG["seeds_model"]:
        t0 = time.perf_counter()
        clf = HistGradientBoostingClassifier(random_state=s)
        clf.fit(X_tr, y_train)
        elapsed = time.perf_counter() - t0
        probs = clf.predict_proba(X_te)[:, 1]
        preds = (probs >= CONFIG["threshold"]).astype(int)
        probs_all.append(probs)
        regs.append({
            "modelo": "GBDT_Base", "seed": s, "time_sec": elapsed,
            "f1": f1_score(y_test, preds), "recall": recall_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "pr_auc": average_precision_score(y_test, probs),
            "bal_acc": balanced_accuracy_score(y_test, preds),
            "fn": int(((y_test == 1) & (preds == 0)).sum()),
            "fp": int(((y_test == 0) & (preds == 1)).sum())
        })
    return regs, np.mean(probs_all, axis=0)

ratio_peso = round(int((y_train == 0).sum()) / int((y_train == 1).sum()), 4)
r_gbdt, p_gbdt = evaluar_gbdt_test()
r_c0, p_c0 = evaluar_mlp_test(1.0, 0.0, "C0_MLP_Base")
r_c1, p_c1 = evaluar_mlp_test(ratio_peso, 0.0, "C1_MLP_Ponderado")
r_c2, p_c2 = evaluar_mlp_test(ratio_peso, 0.2, "C2_MLP_Pond_Dropout")

df_all = pd.DataFrame(r_gbdt + r_c0 + r_c1 + r_c2)
df_all.to_csv("results_p3/P3_test_por_semilla.csv", index=False)

resumen = df_all.groupby("modelo", sort=False).agg(
    F1_mean=("f1", "mean"), F1_std=("f1", "std"),
    Rec_mean=("recall", "mean"), Rec_std=("recall", "std"),
    Prec_mean=("precision", "mean"), Prec_std=("precision", "std"),
    PRAUC_mean=("pr_auc", "mean"), PRAUC_std=("pr_auc", "std"),
    BalAcc_mean=("bal_acc", "mean"), FN_mean=("fn", "mean"),
    FP_mean=("fp", "mean"), Tiempo_tot_s=("time_sec", "sum")
).reset_index()

print("\n=== RESULTADOS FINALES EN PRUEBA SELLADA (test.csv; N=664; 214 DESERTORES) ===")
print(resumen.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# 4. Contraste Bootstrap pareado (B=2000) contra GBDT
def boot_pareado(y_true, pa, pb, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ya, yb = (pa >= 0.5).astype(int), (pb >= 0.5).astype(int)
    d_obs = f1_score(y_true, ya) - f1_score(y_true, yb)
    deltas = np.array([
        f1_score(y_true[idx], ya[idx]) - f1_score(y_true[idx], yb[idx])
        for idx in (rng.integers(0, n, size=n) for _ in range(B))
    ])
    low, high = np.percentile(deltas, [2.5, 97.5])
    return d_obs, low, high

print("\n=== CONTRASTE DE HIPOTESIS H0 EN TEST (BOOTSTRAP B=2000, IC 95%) ===")
for nom, p_mod in [("C0_MLP_Base", p_c0), ("C1_MLP_Ponderado", p_c1), ("C2_MLP_Pond_Dropout", p_c2)]:
    d, lo, hi = boot_pareado(y_test, p_mod, p_gbdt)
    excluye = (lo > 0) or (hi < 0)
    print(f"{nom} vs GBDT: Delta={d:+.3f}, IC95%=[{lo:+.3f}, {hi:+.3f}], Excluye_0={excluye}")

# 5. Analisis de un caso real de fallo (Falso Negativo de alta confianza en C2)
col_grade = mapear_columnas(df_test, ["Curricular units 1st sem (grade)"])[0]
col_app = mapear_columnas(df_test, ["Curricular units 1st sem (approved)"])[0]
col_tuition = mapear_columnas(df_test, ["Tuition fees up to date"])[0]
fn_idx = np.where((y_test == 1) & (p_c2 < 0.5))[0]
peor_fn = fn_idx[np.argmin(p_c2[fn_idx])]
print(
    f"\n=== EJEMPLO DE FALLO (Falso Negativo mas extremo en C2) ===\n"
    f"Indice test: {peor_fn} | Prob predicha: {p_c2[peor_fn]:.3f} | Real: Dropout\n"
    f"Unidades aprobadas 1er sem: {df_test.iloc[peor_fn][col_app]} | "
    f"Promedio 1er sem: {df_test.iloc[peor_fn][col_grade]:.2f} | "
    f"Pagos al dia: {df_test.iloc[peor_fn][col_tuition]}"
)

# 6. Equidad por subgrupo (Genero) en C2
col_gen = mapear_columnas(df_test, ["Gender"])[0]
preds_c2 = (p_c2 >= 0.5).astype(int)
print("\n=== AUDITORIA DE EQUIDAD POR GENERO (C2_MLP_Pond_Dropout) ===")
for g in sorted(df_test[col_gen].unique()):
    m = (df_test[col_gen].values == g)
    print(f"Gender={g} (n={m.sum()}): F1={f1_score(y_test[m], preds_c2[m]):.3f}, Recall={recall_score(y_test[m], preds_c2[m]):.3f}")
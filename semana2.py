# ==============================================================================
# DSC409 - Seminario de Redes Neuronales | Equipo VII
# Actividad P2: Laboratorio experimental e innovación (PoC v2.0)
# Autores: José Antonio Contreras Flores y Karla Georgina Olivo Bernal
# ==============================================================================

import os
import time
import json
import hashlib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    average_precision_score,
    balanced_accuracy_score
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. CONFIGURACIÓN CONGELADA (PROTOCOLO v1.0 -> v2.0)
# ------------------------------------------------------------------------------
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
    "alpha": 0.05,
    "practical_margin": 0.02
}

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

device = torch.device("cpu")  # Presupuesto computacional ordinario en CPU[cite: 4]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------------------------
# 2. CARGA, VERIFICACIÓN DE INTEGRIDAD Y PARTICIONES CONGELADAS (70/15/15)
# ------------------------------------------------------------------------------
def cargar_datos():
    """
    Carga data/train.csv y data/val.csv si ya existen desde P1;
    de lo contrario, los regenera de forma idéntica desde data_raw/data.csv
    (o vía ucimlrepo si está instalado) y sella test.csv.
    """
    if os.path.exists("data/train.csv") and os.path.exists("data/val.csv"):
        df_train = pd.read_csv("data/train.csv")
        df_val = pd.read_csv("data/val.csv")
        print(f"[OK] Particiones P1 cargadas. SHA-256 val.csv: {sha256_file('data/val.csv')[:16]}...")
        return df_train, df_val

    if os.path.exists("data_raw/data.csv"):
        df = pd.read_csv("data_raw/data.csv", sep=None, engine="python")
    else:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=697)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        os.makedirs("data_raw", exist_ok=True)
        df.to_csv("data_raw/data.csv", index=False)

    # Normalizar nombres de columnas por posibles variaciones de tabulación en UCI
    df.columns = [c.strip() for c in df.columns]
    target_col = "Target"

    # Partición estratificada 70/15/15 por las 3 clases originales (semilla 42)[cite: 4]
    df_train, df_temp = train_test_split(
        df, test_size=0.30, stratify=df[target_col], random_state=CONFIG["seed_split"]
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp[target_col], random_state=CONFIG["seed_split"]
    )

    df_train.to_csv("data/train.csv", index=False)
    df_val.to_csv("data/val.csv", index=False)
    df_test.to_csv("data/test.csv", index=False)  # SELLADO HASTA P3[cite: 4]

    manifest = {
        "train_sha256": sha256_file("data/train.csv"),
        "val_sha256": sha256_file("data/val.csv"),
        "test_sha256": sha256_file("data/test.csv"),
        "note": "Particiones congeladas v1.0. test.csv sellado hasta P3."
    }
    with open("data/MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("[OK] Particiones generadas y verificadas en data/MANIFEST.json.")
    return df_train, df_val

df_train, df_val = cargar_datos()

# Etiqueta binaria: Dropout = 1, Graduate/Enrolled = 0[cite: 4]
y_train_full = (df_train["Target"].str.strip() == "Dropout").astype(int).values
y_val = (df_val["Target"].str.strip() == "Dropout").astype(int).values

# Definición de las 30 variables de la ventana temprana (Apéndice B de P1)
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

# Emparejamiento flexible de nombres de columnas (algunas versiones UCI tienen \t al final)
def mapear_columnas(df, cols_objetivo):
    mapa = {}
    for c_obj in cols_objetivo:
        for c_real in df.columns:
            if c_real.strip().lower() == c_obj.strip().lower():
                mapa[c_obj] = c_real
                break
    return [mapa[c] for c in cols_objetivo]

NOMINAL_REAL = mapear_columnas(df_train, NOMINAL_COLS)
BINARY_REAL = mapear_columnas(df_train, BINARY_COLS)
NUMERIC_REAL = mapear_columnas(df_train, NUMERIC_COLS)

# ------------------------------------------------------------------------------
# 3. PREPROCESAMIENTO AJUSTADO SOLO EN ENTRENAMIENTO (SIN FUGA DE DATOS)
# ------------------------------------------------------------------------------
def preparar_matrices(df_tr, df_va, excluir_pagos=False):
    bin_cols = BINARY_REAL.copy()
    if excluir_pagos:
        pagos = set(mapear_columnas(df_tr, ["Debtor", "Tuition fees up to date"]))
        bin_cols = [c for c in bin_cols if c not in pagos]

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_REAL),
            ("nom", OneHotEncoder(min_frequency=10, handle_unknown="ignore", sparse_output=False), NOMINAL_REAL),
            ("bin", "passthrough", bin_cols)
        ]
    )
    X_tr = preprocesador.fit_transform(df_tr)
    X_va = preprocesador.transform(df_va)
    return X_tr.astype(np.float32), X_va.astype(np.float32)

# ------------------------------------------------------------------------------
# 4. ARQUITECTURA MLP EN PYTORCH (121-32-1 / 119-32-1)
# ------------------------------------------------------------------------------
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

def entrenar_y_evaluar_semilla(X_tr_full, y_tr_full, X_va, y_va, seed, pos_weight_val=1.0, dropout_p=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # División interna 90/10 sobre train para parada temprana (idéntica al protocolo P1)[cite: 4]
    X_tr, X_es, y_tr, y_es = train_test_split(
        X_tr_full, y_tr_full,
        test_size=CONFIG["val_inner_frac"],
        stratify=y_tr_full,
        random_state=seed
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=CONFIG["batch_size"],
        shuffle=True
    )

    X_es_t = torch.tensor(X_es, device=device)
    y_es_t = torch.tensor(y_es, dtype=torch.float32, device=device)
    X_va_t = torch.tensor(X_va, device=device)

    model = MLPDesercion(X_tr_full.shape[1], CONFIG["hidden_dim"], dropout_p=dropout_p).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )

    best_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            es_logits = model(X_es_t)
            es_loss = criterion(es_logits, y_es_t).item()

        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            best_epoch = epoch
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= CONFIG["patience"]:
                break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_weights)
    model.eval()

    with torch.no_grad():
        probs_va = torch.sigmoid(model(X_va_t)).cpu().numpy()

    preds_va = (probs_va >= CONFIG["threshold"]).astype(int)

    metrics = {
        "seed": seed,
        "input_dim": X_tr_full.shape[1],
        "best_epoch": best_epoch,
        "val_inner_loss": best_loss,
        "time_sec": elapsed,
        "f1_desercion": f1_score(y_va, preds_va, pos_label=1),
        "recall_desercion": recall_score(y_va, preds_va, pos_label=1),
        "precision_desercion": precision_score(y_va, preds_va, pos_label=1),
        "pr_auc": average_precision_score(y_va, probs_va),
        "f1_macro": f1_score(y_va, preds_va, average="macro"),
        "balanced_acc": balanced_accuracy_score(y_va, preds_va),
        "fn_count": int(((y_va == 1) & (preds_va == 0)).sum()),
        "fp_count": int(((y_va == 0) & (preds_va == 1)).sum())
    }
    return metrics, probs_va

# ------------------------------------------------------------------------------
# 5. EJECUCIÓN DE LAS 4 CONDICIONES EXPERIMENTALES (VALIDACIÓN)
# ------------------------------------------------------------------------------
n_pos = int((y_train_full == 1).sum())
n_neg = int((y_train_full == 0).sum())
ratio_peso = round(n_neg / n_pos, 4)
print(f"Razón de desbalance en train (N_neg / N_pos): {n_neg} / {n_pos} = {ratio_peso}")

X_tr_121, X_va_121 = preparar_matrices(df_train, df_val, excluir_pagos=False)
X_tr_119, X_va_119 = preparar_matrices(df_train, df_val, excluir_pagos=True)

CONDICIONES = {
    "C0_MLP_Base_PyTorch": {"X_tr": X_tr_121, "X_va": X_va_121, "pos_weight": 1.0,        "dropout": 0.0},
    "C1_MLP_Ponderado":    {"X_tr": X_tr_121, "X_va": X_va_121, "pos_weight": ratio_peso, "dropout": 0.0},
    "C2_MLP_Pond_Dropout": {"X_tr": X_tr_121, "X_va": X_va_121, "pos_weight": ratio_peso, "dropout": 0.2},
    "C3_MLP_Sin_Pagos":    {"X_tr": X_tr_119, "X_va": X_va_119, "pos_weight": ratio_peso, "dropout": 0.0},
}

registros = []
probabilidades_val = {}

for nombre_cond, cfg in CONDICIONES.items():
    probs_semillas = []
    for s in CONFIG["seeds_model"]:
        m, probs = entrenar_y_evaluar_semilla(
            cfg["X_tr"], y_train_full, cfg["X_va"], y_val,
            seed=s, pos_weight_val=cfg["pos_weight"], dropout_p=cfg["dropout"]
        )
        m["condicion"] = nombre_cond
        registros.append(m)
        probs_semillas.append(probs)
    probabilidades_val[nombre_cond] = np.mean(probs_semillas, axis=0)

df_res = pd.DataFrame(registros)
df_res.to_csv("results/P2_validacion.csv", index=False)

# Resumen estadístico (Media ± DE sobre 5 semillas)
resumen = df_res.groupby("condicion", sort=False).agg(
    F1_mean=("f1_desercion", "mean"),
    F1_std=("f1_desercion", "std"),
    Recall_mean=("recall_desercion", "mean"),
    Recall_std=("recall_desercion", "std"),
    Prec_mean=("precision_desercion", "mean"),
    Prec_std=("precision_desercion", "std"),
    PRAUC_mean=("pr_auc", "mean"),
    PRAUC_std=("pr_auc", "std"),
    FN_mean=("fn_count", "mean"),
    Epocas_mean=("best_epoch", "mean"),
    Tiempo_tot_s=("time_sec", "sum")
).reset_index()

print("\n=== TABLA RESUMEN EN VALIDACIÓN (N=664; 213 DESERTORES) ===")
print(resumen.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ------------------------------------------------------------------------------
# 6. CONTRASTE PAREADO MEDIANTE BOOTSTRAP (B = 2000, IC 95%) FRENTE A C0
# ------------------------------------------------------------------------------
def bootstrap_pareado_f1(y_true, probs_a, probs_b, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds_a = (probs_a >= CONFIG["threshold"]).astype(int)
    preds_b = (probs_b >= CONFIG["threshold"]).astype(int)

    delta_obs = f1_score(y_true, preds_a) - f1_score(y_true, preds_b)
    deltas = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        deltas[b] = f1_score(y_true[idx], preds_a[idx]) - f1_score(y_true[idx], preds_b[idx])

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return delta_obs, ci_low, ci_high

contrastes = []
for cond in ["C1_MLP_Ponderado", "C2_MLP_Pond_Dropout", "C3_MLP_Sin_Pagos"]:
    d_obs, low, high = bootstrap_pareado_f1(
        y_val, probabilidades_val[cond], probabilidades_val["C0_MLP_Base_PyTorch"],
        B=CONFIG["bootstrap_B"], seed=CONFIG["seed_split"]
    )
    contrastes.append({
        "Comparacion": f"{cond} vs C0_Base",
        "Delta_F1": d_obs,
        "IC95_inf": low,
        "IC95_sup": high,
        "Excluye_0": bool((low > 0) or (high < 0)),
        "Relevancia_practica(|Delta|>=0.02)": bool(abs(d_obs) >= CONFIG["practical_margin"])
    })

df_boot = pd.DataFrame(contrastes)
df_boot.to_csv("results/P2_contraste_bootstrap.csv", index=False)

print("\n=== CONTRASTE BOOTSTRAP PAREADO EN VALIDACIÓN (B=2000) ===")
print(df_boot.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ------------------------------------------------------------------------------
# 7. FIGURA COMPARATIVA PARA EL INFORME P2 (BITÁCORA VISUAL)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
etiquetas_cortas = ["C0\n(Base)", "C1\n(Pond.)", "C2\n(Pond.+Drop)", "C3\n(Sin pagos)"]
cond_keys = list(CONDICIONES.keys())
colores = ["#64748b", "#0f766e", "#0369a1", "#b45309"]

# Panel (a): F1 por semilla y media
for i, ck in enumerate(cond_keys):
    sub = df_res[df_res["condicion"] == ck]["f1_desercion"].values
    jitter = np.linspace(-0.08, 0.08, len(sub))
    axes[0].scatter(np.repeat(i, len(sub)) + jitter, sub, color=colores[i], s=45, alpha=0.85, zorder=3)
    axes[0].hlines(sub.mean(), i - 0.22, i + 0.22, color=colores[i], linewidth=2.2, zorder=4)

axes[0].set_xticks(range(len(cond_keys)))
axes[0].set_xticklabels(etiquetas_cortas)
axes[0].set_ylabel("F1 (clase deserción)")
axes[0].set_title("(a) Estabilidad y F1 por semilla en validación")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# Panel (b): Compromiso Recall vs Precisión (media ± DE)
for i, ck in enumerate(cond_keys):
    sub = df_res[df_res["condicion"] == ck]
    axes[1].errorbar(
        sub["recall_desercion"].mean(), sub["precision_desercion"].mean(),
        xerr=sub["recall_desercion"].std(), yerr=sub["precision_desercion"].std(),
        fmt="o", color=colores[i], ecolor=colores[i], elinewidth=1.5, capsize=4, markersize=7,
        label=etiquetas_cortas[i].replace("\n", " ")
    )

axes[1].set_xlabel("Recall (deserción)")
axes[1].set_ylabel("Precisión (deserción)")
axes[1].set_title("(b) Desplazamiento Recall vs. Precisión")
axes[1].grid(True, linestyle="--", alpha=0.4)
axes[1].legend(frameon=True, fontsize=8.5)

plt.tight_layout()
plt.savefig("results/P2_comparativa_validacion.png", dpi=300)
print("\n[OK] Artefactos guardados en results/P2_validacion.csv, results/P2_contraste_bootstrap.csv y results/P2_comparativa_validacion.png")

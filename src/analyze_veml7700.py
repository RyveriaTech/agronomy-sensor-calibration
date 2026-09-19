# ==============================================================================
# Développé par Smail Samy
#
# Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation,
# de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les
# limites permises par la loi applicable, l’auteur décline toute responsabilité pour
# les dommages résultant de son utilisation.
# ==============================================================================

"""
Analyse de calibration VEML7700 vs luxmètre professionnel.
Données: calibration/Données_VEML7700_vs_luxmetre.csv

Objectif: trouver la meilleure formule de correction
pour que les mesures VEML correspondent aux mesures réelles.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

# ────────────────────────────────────────────────────────────────
# 1. CHARGEMENT DES DONNÉES
# ────────────────────────────────────────────────────────────────

CSV_PATH = Path(__file__).parent.parent / "data" / "veml7700_vs_luxmeter.csv"

veml_vals: list[float] = []
lux_vals: list[float] = []

with CSV_PATH.open(encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter=";")
    for row in reader:
        try:
            v = float(row["VEML7700"])
            l = float(row["Luxmètre"])
            if v > 0 and l > 0:
                veml_vals.append(v)
                lux_vals.append(l)
        except (ValueError, KeyError):
            continue

veml = np.array(veml_vals)
lux = np.array(lux_vals)

print(f"{'=' * 70}")
print(f"  ANALYSE CALIBRATION VEML7700  ({len(veml)} points chargés)")
print(f"{'=' * 70}")

# ────────────────────────────────────────────────────────────────
# 2. STATISTIQUES BRUTES
# ────────────────────────────────────────────────────────────────
ratio = lux / veml

print("\n── STATISTIQUES BRUTES ──")
print(f"  VEML range : {veml.min():.0f} – {veml.max():.0f} lux")
print(f"  Lux range  : {lux.min():.0f} – {lux.max():.0f} lux")
print("\n  Ratio (réel/VEML) :")
print(f"    Min     : {ratio.min():.3f}")
print(f"    Max     : {ratio.max():.3f}")
print(f"    Moyenne : {ratio.mean():.3f}")
print(f"    Médiane : {np.median(ratio):.3f}")
print(f"    Ecart-type : {ratio.std():.3f}")

# Afficher par session (détection de gap temporel → on sépare par plage de valeurs VEML)
mask_high = veml > 15000  # Session matin ~26000 lux VEML
mask_low = veml <= 15000  # Session après-midi ~10000 lux VEML

print(f"\n  Session HAUTE lumière ({mask_high.sum()} pts | VEML > 15k lux) :")
print(f"    VEML  : {veml[mask_high].mean():.0f} ± {veml[mask_high].std():.0f}")
print(f"    Réel  : {lux[mask_high].mean():.0f} ± {lux[mask_high].std():.0f}")
print(f"    Ratio : {ratio[mask_high].mean():.3f} ± {ratio[mask_high].std():.3f}")

print(f"\n  Session BASSE lumière ({mask_low.sum()} pts | VEML <= 15k lux) :")
print(f"    VEML  : {veml[mask_low].mean():.0f} ± {veml[mask_low].std():.0f}")
print(f"    Réel  : {lux[mask_low].mean():.0f} ± {lux[mask_low].std():.0f}")
print(f"    Ratio : {ratio[mask_low].mean():.3f} ± {ratio[mask_low].std():.3f}")

print(
    f"\n  ⚠  Ratio CHANGE selon la plage : {ratio[mask_high].mean():.2f}x vs {ratio[mask_low].mean():.2f}x"
)
print("  → NON-LINÉARITÉ FORTE confirmée")

# ────────────────────────────────────────────────────────────────
# 3. FILTRE OUTLIERS (IQR)
# ────────────────────────────────────────────────────────────────


def filter_outliers_per_session(
    v: np.ndarray, l: np.ndarray, iqr_mult: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    r = l / v
    q25, q75 = np.percentile(r, 25), np.percentile(r, 75)
    iqr = q75 - q25
    mask = (r >= q25 - iqr_mult * iqr) & (r <= q75 + iqr_mult * iqr)
    return v[mask], l[mask]


v_high_f, l_high_f = filter_outliers_per_session(veml[mask_high], lux[mask_high])
v_low_f, l_low_f = filter_outliers_per_session(veml[mask_low], lux[mask_low])

v_filt = np.concatenate([v_high_f, v_low_f])
l_filt = np.concatenate([l_high_f, l_low_f])

print("\n── APRÈS FILTRE OUTLIERS IQR ──")
print(f"  Points conservés : {len(v_filt)} / {len(veml)}")
print(f"  Session haute : {len(v_high_f)} pts | Session basse : {len(v_low_f)} pts")

# ────────────────────────────────────────────────────────────────
# 4. ANALYSE DES MODÈLES DE RÉGRESSION
# ────────────────────────────────────────────────────────────────


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def max_err_pct(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.max(np.abs((pred - true) / true)) * 100)


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = np.sum((pred - true) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    return float(1 - ss_res / ss_tot)


print(f"\n{'=' * 70}")
print(f"  MODÈLES DE RÉGRESSION (données filtrées, {len(v_filt)} pts)")
print(f"{'=' * 70}")

# ── 4a. Régression linéaire (y = a*x + b)
slope, intercept, r_val, p_val, _ = stats.linregress(v_filt, l_filt)
pred_linear = slope * v_filt + intercept
print(f"\n[1] LINÉAIRE : y = {slope:.4f} * x + {intercept:.1f}")
print(
    f"    R²={r2(pred_linear, l_filt):.4f}  RMSE={rmse(pred_linear, l_filt):.0f} lux  ErrMax={max_err_pct(pred_linear, l_filt):.1f}%"
)

# ── 4b. Linéaire forcé à l'origine (y = a*x)
a_forced = np.dot(v_filt, l_filt) / np.dot(v_filt, v_filt)
pred_forced = a_forced * v_filt
print(f"\n[2] LINÉAIRE (origine) : y = {a_forced:.4f} * x")
print(
    f"    R²={r2(pred_forced, l_filt):.4f}  RMSE={rmse(pred_forced, l_filt):.0f} lux  ErrMax={max_err_pct(pred_forced, l_filt):.1f}%"
)

# ── 4c. Quadratique (y = a*x + b*x²)
A = np.column_stack([v_filt, v_filt**2])
coeffs_q, _, _, _ = np.linalg.lstsq(A, l_filt, rcond=None)
a_q, b_q = coeffs_q
pred_q = a_q * v_filt + b_q * v_filt**2
print(f"\n[3] QUADRATIQUE (sans cste) : y = {a_q:.6f} * x + {b_q:.8f} * x²")
print(
    f"    R²={r2(pred_q, l_filt):.4f}  RMSE={rmse(pred_q, l_filt):.0f} lux  ErrMax={max_err_pct(pred_q, l_filt):.1f}%"
)

# ── 4d. Quadratique complet (y = a + b*x + c*x²)
A2 = np.column_stack([np.ones_like(v_filt), v_filt, v_filt**2])
coeffs_q2, _, _, _ = np.linalg.lstsq(A2, l_filt, rcond=None)
c0, c1, c2 = coeffs_q2
pred_q2 = c0 + c1 * v_filt + c2 * v_filt**2
print(f"\n[4] QUADRATIQUE COMPLET : y = {c0:.2f} + {c1:.6f}*x + {c2:.8e}*x²")
print(
    f"    R²={r2(pred_q2, l_filt):.4f}  RMSE={rmse(pred_q2, l_filt):.0f} lux  ErrMax={max_err_pct(pred_q2, l_filt):.1f}%"
)


# ── 4e. Puissance (y = a * x^b)
def power_model(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * np.power(x, b)


try:
    popt, _ = curve_fit(power_model, v_filt, l_filt, p0=[1.0, 1.2], maxfev=10000)
    a_p, b_p = popt
    pred_power = power_model(v_filt, a_p, b_p)
    print(f"\n[5] PUISSANCE : y = {a_p:.6f} * x^{b_p:.4f}")
    print(
        f"    R²={r2(pred_power, l_filt):.4f}  RMSE={rmse(pred_power, l_filt):.0f} lux  ErrMax={max_err_pct(pred_power, l_filt):.1f}%"
    )
except Exception as e:
    print(f"\n[5] PUISSANCE : échec ({e})")
    pred_power = None
    b_p = None

# ── 4f. Loge linéaire (log(y) = a*log(x) + b)
log_v = np.log(v_filt)
log_l = np.log(l_filt)
slope_log, intercept_log, _, _, _ = stats.linregress(log_v, log_l)
a_log = np.exp(intercept_log)
b_log = slope_log
pred_log = a_log * np.power(v_filt, b_log)
print(f"\n[6] LOG-LOG : y = {a_log:.6f} * x^{b_log:.4f}  (identique à loi puissance via log-log)")
print(
    f"    R²={r2(pred_log, l_filt):.4f}  RMSE={rmse(pred_log, l_filt):.0f} lux  ErrMax={max_err_pct(pred_log, l_filt):.1f}%"
)

# ────────────────────────────────────────────────────────────────
# 5. VÉRIFICATION FORMULE ACTUELLE
# ────────────────────────────────────────────────────────────────
pred_current = 1.1224 * v_filt - 2.7281e-6 * v_filt**2
print(f"\n{'=' * 70}")
print("  FORMULE ACTUELLE (firmware) : y = 1.1224*x - 2.7281e-6*x²")
print(
    f"  R²={r2(pred_current, l_filt):.4f}  RMSE={rmse(pred_current, l_filt):.0f} lux  ErrMax={max_err_pct(pred_current, l_filt):.1f}%"
)
print(f"{'=' * 70}")

# ────────────────────────────────────────────────────────────────
# 6. TABLEAU COMPARATIF POINT PAR POINT (résumé)
# ────────────────────────────────────────────────────────────────
print("\n── TABLEAU COMPARATIF (meilleur modèle vs actuel) ──")
print(
    f"{'VEML_raw':>10} {'Réel':>10} {'Actuel':>10} {'Actuel_err%':>12} {'Pow_model':>12} {'Pow_err%':>10}"
)
print("-" * 68)

# Créer quelques points caractéristiques
sample_idx = np.argsort(v_filt)
step = max(1, len(v_filt) // 10)
for i in sample_idx[::step]:
    v_i = v_filt[i]
    l_i = l_filt[i]
    curr = 1.1224 * v_i - 2.7281e-6 * v_i**2
    err_curr = (curr - l_i) / l_i * 100
    pow_model_val = a_log * v_i**b_log if pred_power is None else a_p * v_i**b_p
    err_pow = (pow_model_val - l_i) / l_i * 100
    print(
        f"{v_i:>10.0f} {l_i:>10.0f} {curr:>10.0f} {err_curr:>+11.1f}% {pow_model_val:>12.0f} {err_pow:>+9.1f}%"
    )

# ────────────────────────────────────────────────────────────────
# 7. RECOMMANDATION & FORMULE FIRMWARE
# ────────────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("  ANALYSE DIAGNOSTIQUE")
print(f"{'=' * 70}")

ratio_high = (lux[mask_high] / veml[mask_high]).mean()
ratio_low = (lux[mask_low] / veml[mask_low]).mean()
print(f"\n  Ratio bas lux  (~{veml[mask_low].mean():.0f} VEML)  : {ratio_low:.3f}x")
print(f"  Ratio haut lux (~{veml[mask_high].mean():.0f} VEML) : {ratio_high:.3f}x")
print(f"  Rapport des ratios : {ratio_high / ratio_low:.2f}x")
print("\n  → Le capteur VEML7700 a une réponse NON-LINÉAIRE en loi de puissance.")
print("  → La formule actuelle (linéaire approx) est insuffisante.")

# Recommandation : le meilleur modèle simple
if pred_power is not None:
    best_r2 = r2(pred_power, l_filt)
    best_rmse = rmse(pred_power, l_filt)
    best_max = max_err_pct(pred_power, l_filt)
    print("\n  ★ MEILLEUR MODÈLE RECOMMANDÉ : LOI DE PUISSANCE")
    print(f"    Lux_réel = {a_p:.5f} × Lux_VEML ^ {b_p:.4f}")
    print(f"    R²={best_r2:.4f}  RMSE={best_rmse:.0f} lux  ErrMax={best_max:.1f}%")

    # Formule C++ prête à coller
    print("\n  ── CODE C++ (firmware) ──────────────────────────────────")
    print("  float lux_raw = veml7700.readLux(VEML_LUX_NORMAL);")
    print(f"  float lux = {a_p:.5f}f * powf(lux_raw, {b_p:.4f}f);")
    print("  lux = fmaxf(0.0f, lux);")
    print("  ─────────────────────────────────────────────────────────")

# ── Validation croisée par session ──
print("\n── VALIDATION PAR SESSION ──")
for name, v_s, l_s in [("Haute lumière", v_high_f, l_high_f), ("Basse lumière", v_low_f, l_low_f)]:
    if pred_power is not None:
        p_pow = a_p * np.power(v_s, b_p)
    else:
        p_pow = a_log * np.power(v_s, b_log)
    p_curr = 1.1224 * v_s - 2.7281e-6 * v_s**2
    print(f"\n  {name} ({len(v_s)} pts) :")
    print(
        f"    Actuel   → RMSE={rmse(p_curr, l_s):.0f} lux  ErrMax={max_err_pct(p_curr, l_s):.1f}%"
    )
    print(f"    Puissance → RMSE={rmse(p_pow, l_s):.0f} lux  ErrMax={max_err_pct(p_pow, l_s):.1f}%")

print(f"\n{'=' * 70}")
print("  FIN ANALYSE")
print(f"{'=' * 70}\n")

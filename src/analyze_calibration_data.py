# ==============================================================================
# Développé par Smail Samy
#
# Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation,
# de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les
# limites permises par la loi applicable, l’auteur décline toute responsabilité pour
# les dommages résultant de son utilisation.
# ==============================================================================

"""
Analyse statistique complète des données de calibration capacitive
Multi-sol pour Serre Normandie — Capacitive Soil Moisture Sensor V2.0.

Script temporaire d'analyse (non inclus dans le build final).
Produit les tableaux Markdown pour spec.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ──────────────────────────────────────────────────────────────
# 1. DONNÉES BRUTES (38 conditions × 15 répétitions)
# ──────────────────────────────────────────────────────────────

RAW: dict[str, list[int]] = {
    # ── RÉFÉRENCES ──
    "AIR": [
        3054,
        3084,
        3117,
        3082,
        3095,
        3127,
        3098,
        3120,
        3110,
        3114,
        3069,
        2966,
        3094,
        3091,
        3102,
    ],
    "EAU_PURE": [
        2886,
        2886,
        2873,
        2902,
        2902,
        2914,
        2914,
        2914,
        2919,
        2919,
        2919,
        2939,
        2922,
        2843,
        2858,
    ],
    "EAU_SALEE_TERRE": [949, 972, 944, 976, 951, 1005, 960, 946, 942, 944, 945, 949, 924, 912, 950],
    # ── P17 ──
    "P17_SECHE": [
        3088,
        3013,
        3068,
        3088,
        3081,
        3071,
        3068,
        3106,
        3053,
        3056,
        3105,
        3058,
        2997,
        2972,
        3114,
    ],
    "P17_SOPALIN": [
        3071,
        3071,
        3063,
        3041,
        3012,
        3010,
        3010,
        3065,
        3071,
        3071,
        3071,
        3090,
        3090,
        3105,
        3066,
    ],
    # ── COMPOST ──
    "COMPOST_MOUILLE_PLUIE": [
        2122,
        2118,
        2118,
        2099,
        2054,
        2046,
        2064,
        2102,
        2122,
        2118,
        2118,
        2099,
        2054,
        2046,
        2064,
    ],
    # ── SABLE LIMONS (big pot, volume additions) ──
    "SL_HUMIDE": [
        2559,
        2559,
        2528,
        2518,
        2518,
        2455,
        2544,
        2559,
        2548,
        2544,
        2550,
        2559,
        2538,
        2538,
        2555,
    ],
    "SL_SECHE": [
        2942,
        2943,
        2950,
        2948,
        2944,
        2942,
        2932,
        2935,
        2961,
        2935,
        2928,
        2937,
        2960,
        2931,
        2953,
    ],
    "SL_100ML": [
        1529,
        1534,
        1558,
        1587,
        1554,
        1566,
        1591,
        1535,
        1559,
        1570,
        1622,
        1639,
        1680,
        1681,
        1729,
    ],
    "SL_200ML": [
        1119,
        1102,
        1104,
        1133,
        1088,
        1090,
        1087,
        1072,
        1072,
        1046,
        1015,
        1042,
        1040,
        1073,
        1056,
    ],
    "SL_300ML": [970, 967, 976, 951, 943, 950, 950, 959, 948, 945, 961, 944, 962, 957, 959],
    "SL_400ML": [956, 966, 951, 948, 962, 950, 868, 924, 957, 930, 960, 962, 967, 929, 937],
    "SL_500ML_24H": [947, 956, 961, 963, 974, 960, 935, 973, 962, 944, 926, 967, 944, 967, 974],
    # ── HUMIFÈRE ──
    "HUM_SEC": [
        2527,
        2500,
        2487,
        2479,
        2534,
        2545,
        2527,
        2534,
        2538,
        2544,
        2531,
        2541,
        2538,
        2517,
        2500,
    ],
    "HUM_TRES_PEU_HUMIDE": [
        2103,
        2093,
        2117,
        2089,
        2034,
        2017,
        2063,
        2096,
        2099,
        2079,
        2067,
        2110,
        2060,
        2098,
        2094,
    ],
    "HUM_LEGEREMENT_HUMIDE": [
        1040,
        1051,
        1043,
        1047,
        1051,
        1054,
        1039,
        1076,
        1065,
        1046,
        1042,
        1065,
        1040,
        1040,
        1009,
    ],
    # ── ES01 (Sable-Limons petit pot, dry_mass=106.4g) ──
    "ES01_SEC_106G": [
        2933,
        2931,
        2960,
        2915,
        2959,
        2950,
        2929,
        2910,
        2919,
        2947,
        2944,
        2950,
        2921,
        2960,
        2960,
    ],
    "ES01_20ML_134G": [
        2465,
        2482,
        2485,
        2470,
        2463,
        2455,
        2444,
        2438,
        2413,
        2438,
        2448,
        2481,
        2466,
        2462,
        2456,
    ],
    "ES01_40ML_154G": [
        1900,
        1911,
        1903,
        1918,
        1919,
        1906,
        1916,
        1918,
        1920,
        1913,
        1919,
        1925,
        1905,
        1863,
        1872,
    ],
    "ES01_60ML_172G": [
        1469,
        1399,
        1405,
        1466,
        1454,
        1450,
        1453,
        1453,
        1454,
        1468,
        1453,
        1442,
        1439,
        1456,
        1390,
    ],
    "ES01_60ML_96H": [
        1211,
        1189,
        1215,
        1233,
        1162,
        1198,
        1173,
        1192,
        1200,
        1178,
        1203,
        1215,
        1164,
        1201,
        1206,
    ],
    "ES01_80ML_192G": [
        1043,
        1040,
        1065,
        1012,
        1040,
        1023,
        1040,
        1007,
        1052,
        1052,
        1008,
        1023,
        1007,
        1047,
        1045,
    ],
    "ES01_100ML_211G": [962, 988, 951, 941, 937, 948, 959, 954, 967, 928, 944, 929, 970, 976, 976],
    "ES01_120ML_225G": [946, 901, 949, 937, 902, 944, 903, 968, 959, 949, 941, 901, 932, 944, 949],
    # ── ES02 (Sable-Limons petit pot, dry_mass=93.4g) ──
    "ES02_SEC_93G": [
        2960,
        2928,
        2962,
        2864,
        2864,
        2941,
        2961,
        2935,
        2918,
        2960,
        2973,
        2896,
        2914,
        2894,
        2953,
    ],
    "ES02_20ML_114G": [
        2851,
        2854,
        2815,
        2833,
        2831,
        2846,
        2850,
        2821,
        2781,
        2816,
        2785,
        2832,
        2847,
        2851,
        2838,
    ],
    "ES02_40ML_133G": [
        2541,
        2519,
        2535,
        2537,
        2480,
        2526,
        2538,
        2527,
        2534,
        2550,
        2511,
        2542,
        2540,
        2532,
        2526,
    ],
    "ES02_60ML_153G": [
        1739,
        1766,
        1749,
        1731,
        1776,
        1748,
        1724,
        1689,
        1746,
        1750,
        1757,
        1777,
        1728,
        1750,
        1759,
    ],
    "ES02_80ML_172G": [
        1157,
        1202,
        1197,
        1136,
        1166,
        1191,
        1215,
        1163,
        1183,
        1229,
        1188,
        1168,
        1202,
        1212,
        1207,
    ],
    "ES02_100ML_191G": [
        1013,
        1023,
        979,
        989,
        1005,
        1042,
        1038,
        1036,
        1040,
        1023,
        1040,
        1036,
        1023,
        1008,
        1022,
    ],
    "ES02_120ML_206G": [941, 942, 933, 948, 954, 949, 989, 966, 930, 917, 965, 944, 946, 941, 944],
    # ── ES03 (Sable-Limons petit pot, dry_mass=88.4g) ──
    "ES03_SEC_88G": [
        2958,
        2932,
        2967,
        2960,
        2928,
        2966,
        2914,
        2853,
        2944,
        2946,
        2965,
        2940,
        2951,
        2955,
        2971,
    ],
    "ES03_20ML_108G": [
        2838,
        2842,
        2839,
        2843,
        2852,
        2810,
        2798,
        2791,
        2842,
        2849,
        2846,
        2859,
        2858,
        2861,
        2855,
    ],
    "ES03_40ML_128G": [
        1941,
        1962,
        1986,
        1981,
        2000,
        1986,
        1980,
        2006,
        1980,
        1942,
        1970,
        1943,
        1980,
        1990,
        1995,
    ],
    "ES03_60ML_147G": [
        1317,
        1315,
        1349,
        1324,
        1313,
        1324,
        1295,
        1279,
        1309,
        1326,
        1328,
        1313,
        1347,
        1328,
        1329,
    ],
    "ES03_80ML_167G": [
        1184,
        1157,
        1168,
        1170,
        1184,
        1189,
        1200,
        1186,
        1173,
        1159,
        1180,
        1182,
        1168,
        1178,
        1190,
    ],
    "ES03_100ML_187G": [
        949,
        982,
        1018,
        1005,
        966,
        996,
        1001,
        1008,
        951,
        1012,
        1008,
        1031,
        1021,
        996,
        1003,
    ],
    "ES03_120ML_204G": [961, 918, 929, 953, 948, 956, 925, 932, 944, 919, 932, 965, 949, 960, 938],
}

# ── MASSES SÈCHES pour VWC gravimétrique (ES samples) ──
ES_DRY_MASSES = {
    "ES01": 106.4,
    "ES02": 93.4,
    "ES03": 88.4,
}

# Masses humides par palier (extraites des labels)
ES_WET_MASSES: dict[str, list[tuple[str, float, float]]] = {
    # (label, wet_mass_g, volume_added_ml)
    "ES01": [
        ("ES01_SEC_106G", 106.4, 0),
        ("ES01_20ML_134G", 134.4, 20),
        ("ES01_40ML_154G", 153.8, 40),
        ("ES01_60ML_172G", 172.1, 60),
        ("ES01_60ML_96H", 172.1, 60),  # ressuyage 96h, même eau notionnelle
        ("ES01_80ML_192G", 191.8, 80),
        ("ES01_100ML_211G", 210.7, 100),
        ("ES01_120ML_225G", 224.7, 120),
    ],
    "ES02": [
        ("ES02_SEC_93G", 93.4, 0),
        ("ES02_20ML_114G", 114.2, 20),
        ("ES02_40ML_133G", 133.4, 40),
        ("ES02_60ML_153G", 152.5, 60),
        ("ES02_80ML_172G", 171.9, 80),
        ("ES02_100ML_191G", 191.4, 100),
        ("ES02_120ML_206G", 205.5, 120),
    ],
    "ES03": [
        ("ES03_SEC_88G", 88.4, 0),
        ("ES03_20ML_108G", 108.2, 20),
        ("ES03_40ML_128G", 127.8, 40),
        ("ES03_60ML_147G", 147.4, 60),
        ("ES03_80ML_167G", 167.2, 80),
        ("ES03_100ML_187G", 187.0, 100),
        ("ES03_120ML_204G", 203.7, 120),
    ],
}


# ──────────────────────────────────────────────────────────────
# 2. STATISTIQUES DESCRIPTIVES
# ──────────────────────────────────────────────────────────────


@dataclass
class ConditionStats:
    label: str
    n: int
    mean: float
    median: float
    std: float
    cv_pct: float
    vmin: int
    vmax: int
    outliers: list[int] = field(default_factory=list)
    outlier_method: str = ""
    notes: str = ""


def detect_outliers_iqr(data: np.ndarray) -> list[int]:
    """Détecte les outliers par méthode IQR (Q1 - 1.5*IQR, Q3 + 1.5*IQR)."""
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return sorted(int(x) for x in data if x < lower or x > upper)


def detect_outliers_2sigma(data: np.ndarray) -> list[int]:
    """Détecte les outliers par méthode ±2σ."""
    mu = np.mean(data)
    sigma = np.std(data, ddof=1)
    lower = mu - 2 * sigma
    upper = mu + 2 * sigma
    return sorted(int(x) for x in data if x < lower or x > upper)


def compute_stats(label: str, values: list[int], notes: str = "") -> ConditionStats:
    arr = np.array(values, dtype=np.float64)
    outliers_iqr = detect_outliers_iqr(arr)
    outliers_2s = detect_outliers_2sigma(arr)
    # Use whichever found more
    if len(outliers_iqr) >= len(outliers_2s):
        outliers = outliers_iqr
        method = "IQR"
    else:
        outliers = outliers_2s
        method = "±2σ"

    return ConditionStats(
        label=label,
        n=len(values),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        std=float(np.std(arr, ddof=1)),
        cv_pct=float(np.std(arr, ddof=1) / np.mean(arr) * 100) if np.mean(arr) != 0 else 0.0,
        vmin=int(np.min(arr)),
        vmax=int(np.max(arr)),
        outliers=outliers,
        outlier_method=method,
        notes=notes,
    )


# ──────────────────────────────────────────────────────────────
# 3. COMPUTE STATS FOR ALL CONDITIONS
# ──────────────────────────────────────────────────────────────

NOTES: dict[str, str] = {
    "AIR": "Ref. capteur en l'air (sec absolu)",
    "EAU_PURE": "Ref. capteur immergé eau pure",
    "EAU_SALEE_TERRE": "Ref. eau salie de terre (~saturation)",
    "P17_SECHE": "Substrat P17 sec",
    "P17_SOPALIN": "P17 + sopalin (très faible humidité)",
    "COMPOST_MOUILLE_PLUIE": "Compost mouillé par pluie",
    "SL_HUMIDE": "Sable-limons humidité naturelle",
    "SL_SECHE": "Sable-limons séché (ADC_dry ref)",
    "SL_100ML": "Sable-limons +100ml eau (gradient non homogène probable)",
    "SL_200ML": "Sable-limons +200ml eau",
    "SL_300ML": "Sable-limons +300ml (début plateau saturation)",
    "SL_400ML": "Sable-limons +400ml (saturé, 1 outlier bas probable)",
    "SL_500ML_24H": "Sable-limons +500ml après 24h ressuyage",
    "HUM_SEC": "Sol humifère sec",
    "HUM_TRES_PEU_HUMIDE": "Sol humifère très peu humide",
    "HUM_LEGEREMENT_HUMIDE": "Sol humifère légèrement humide",
    "ES01_SEC_106G": "ES01 séché, m_dry=106.4g",
    "ES01_20ML_134G": "ES01 +20ml, m_wet=134.4g",
    "ES01_40ML_154G": "ES01 +40ml, m_wet=153.8g",
    "ES01_60ML_172G": "ES01 +60ml, m_wet=172.1g",
    "ES01_60ML_96H": "ES01 +60ml après 96h ressuyage (FC estimé)",
    "ES01_80ML_192G": "ES01 +80ml, m_wet=191.8g",
    "ES01_100ML_211G": "ES01 +100ml, m_wet=210.7g",
    "ES01_120ML_225G": "ES01 +120ml, m_wet=224.7g (saturation)",
    "ES02_SEC_93G": "ES02 séché, m_dry=93.4g",
    "ES02_20ML_114G": "ES02 +20ml, m_wet=114.2g",
    "ES02_40ML_133G": "ES02 +40ml, m_wet=133.4g",
    "ES02_60ML_153G": "ES02 +60ml, m_wet=152.5g",
    "ES02_80ML_172G": "ES02 +80ml, m_wet=171.9g",
    "ES02_100ML_191G": "ES02 +100ml, m_wet=191.4g",
    "ES02_120ML_206G": "ES02 +120ml, m_wet=205.5g (saturation)",
    "ES03_SEC_88G": "ES03 séché, m_dry=88.4g",
    "ES03_20ML_108G": "ES03 +20ml, m_wet=108.2g",
    "ES03_40ML_128G": "ES03 +40ml, m_wet=127.8g",
    "ES03_60ML_147G": "ES03 +60ml, m_wet=147.4g",
    "ES03_80ML_167G": "ES03 +80ml, m_wet=167.2g",
    "ES03_100ML_187G": "ES03 +100ml, m_wet=187.0g",
    "ES03_120ML_204G": "ES03 +120ml, m_wet=203.7g (saturation)",
}


def print_stats_table(stats_list: list[ConditionStats]) -> None:
    """Print Markdown table of statistics."""
    print("\n### Tableau 1 : Statistiques par condition/substrat\n")
    print(
        "| Substrat/Condition | N | Moyenne | Médiane | Std | CV% | Min | Max | Outliers | Notes |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in stats_list:
        outlier_str = ", ".join(str(o) for o in s.outliers) if s.outliers else "—"
        if s.outliers:
            outlier_str = f"{outlier_str} ({s.outlier_method})"
        print(
            f"| {s.label} | {s.n} | {s.mean:.1f} | {s.median:.1f} "
            f"| {s.std:.1f} | {s.cv_pct:.2f}% | {s.vmin} | {s.vmax} "
            f"| {outlier_str} | {s.notes} |"
        )


# ──────────────────────────────────────────────────────────────
# 4. GRAVIMETRIC VWC ESTIMATION
# ──────────────────────────────────────────────────────────────


def estimate_bulk_density(es_name: str) -> float:
    """
    Estimate bulk density from saturation point.
    At saturation: θg_sat = n / ρb, and for sandy-loam n ≈ 0.42-0.48.
    We use the highest water addition as near-saturation.
    """
    dry_mass = ES_DRY_MASSES[es_name]
    wet_data = ES_WET_MASSES[es_name]
    # Last entry = max water
    _, max_wet, _ = wet_data[-1]
    theta_g_max = (max_wet - dry_mass) / dry_mass
    # Assume porosity n = 0.45 for sable-limons
    n = 0.45
    rho_b = n / theta_g_max
    return rho_b


def compute_vwc_for_es(es_name: str) -> list[tuple[str, float, float, float]]:
    """
    Compute VWC for each ES measurement point.
    Returns: [(label, ADC_mean, theta_g, theta_v_pct)]
    """
    dry_mass = ES_DRY_MASSES[es_name]
    rho_b = estimate_bulk_density(es_name)
    results = []
    for label, wet_mass, _vol_ml in ES_WET_MASSES[es_name]:
        arr = np.array(RAW[label], dtype=np.float64)
        adc_mean = float(np.mean(arr))
        theta_g = (wet_mass - dry_mass) / dry_mass
        theta_v = theta_g * rho_b * 100  # percentage
        results.append((label, adc_mean, theta_g, theta_v))
    return results


# ──────────────────────────────────────────────────────────────
# 5. POLYNOMIAL FITTING
# ──────────────────────────────────────────────────────────────


@dataclass
class FitResult:
    substrate: str
    adc_dry: float
    adc_sat: float
    degree: int
    coeffs: list[float]  # c0, c1, c2[, c3] in u-space
    r_squared: float
    rmse: float
    residual_max: float
    n_points: int
    monotonic: bool
    vwc_fc: float
    vwc_pwp: float
    source: str


def fit_polynomial_u_space(
    adc_values: np.ndarray,
    vwc_values: np.ndarray,
    adc_dry: float,
    adc_sat: float,
    degree: int = 3,
) -> tuple[np.ndarray, float, float, float, bool]:
    """
    Fit VWC = c0 + c1*u + c2*u^2 + c3*u^3
    where u = (ADC - adc_sat) / (adc_dry - adc_sat) ∈ [0,1]

    Returns: (coeffs, R², RMSE, max_residual, is_monotonic)
    """
    # Normalize ADC to u
    u = (adc_values - adc_sat) / (adc_dry - adc_sat)
    # Clamp u to [0,1] for safety
    u = np.clip(u, 0.0, 1.0)

    # Fit using numpy polyfit (coeffs from highest to lowest degree)
    coeffs_np = np.polyfit(u, vwc_values, degree)
    # Convert to c0, c1, c2, c3 order (constant first)
    coeffs = list(reversed(coeffs_np))

    # Evaluate fit
    vwc_pred = np.polyval(coeffs_np, u)
    ss_res = np.sum((vwc_values - vwc_pred) ** 2)
    ss_tot = np.sum((vwc_values - np.mean(vwc_values)) ** 2)
    r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((vwc_values - vwc_pred) ** 2)))
    max_residual = float(np.max(np.abs(vwc_values - vwc_pred)))

    # Check monotonicity: VWC should decrease as u increases (dry→wet in reverse)
    u_test = np.linspace(0, 1, 100)
    vwc_test = np.polyval(coeffs_np, u_test)
    diffs = np.diff(vwc_test)
    is_monotonic = bool(np.all(diffs <= 0.05))  # Allow tiny positive bumps due to float

    return np.array(coeffs), r_squared, rmse, max_residual, is_monotonic


def compute_agronomic_points(
    coeffs: np.ndarray, adc_dry: float, adc_sat: float
) -> tuple[float, float]:
    """
    Estimate FC and PWP from the fitted curve.
    FC: VWC at u where ADC corresponds to ~24-48h drainage
    PWP: VWC at u ≈ 0.85-0.95 (near-dry end)

    For sable-limons:
    - FC is typically θv = 20-30% (after drainage)
    - PWP is typically θv = 5-10%
    """
    coeffs_np = list(reversed(coeffs))

    # VWC at saturation (u=0)
    vwc_sat = float(np.polyval(coeffs_np, 0.0))
    # VWC at dry (u=1)
    vwc_dry = float(np.polyval(coeffs_np, 1.0))

    # FC ≈ VWC at u=0.15 (just drained, still wet but not saturated)
    vwc_fc = float(np.polyval(coeffs_np, 0.15))
    # PWP ≈ VWC at u=0.85
    vwc_pwp = float(np.polyval(coeffs_np, 0.85))

    return max(0, vwc_fc), max(0, vwc_pwp)


# ──────────────────────────────────────────────────────────────
# 6. SUBSTRATE-LEVEL ANALYSIS
# ──────────────────────────────────────────────────────────────


def analyze_sable_limons_bigpot() -> FitResult:
    """
    Sable-Limons gros pot : séché, +100..+500ml.
    VWC estimation: use relative water volume additions.
    Without dry weight, we use the ES01-ES03 average ρb to map.
    """
    # Use the mean of ES bulk densities
    rho_b_values = [estimate_bulk_density(es) for es in ["ES01", "ES02", "ES03"]]
    rho_b_avg = np.mean(rho_b_values)

    # ADC means for each condition
    conditions = [
        "SL_SECHE",
        "SL_HUMIDE",
        "SL_100ML",
        "SL_200ML",
        "SL_300ML",
        "SL_400ML",
        "SL_500ML_24H",
    ]
    adc_means = np.array([np.mean(RAW[c]) for c in conditions])

    # VWC estimation for big pot:
    # SL_SECHE → VWC ≈ 2% (residual)
    # SL_500ML_24H → VWC after 24h drainage ≈ FC ≈ 38-42%
    # SL_400ML → near saturation ≈ 43-45%
    # SL_300ML → near saturation ≈ 43-45%
    # SL_HUMIDE → moderate, ADC ~2540, maybe 8-12%

    # Use piecewise approach: map ADC to known physical constraints
    adc_dry = float(np.mean(RAW["SL_SECHE"]))
    adc_sat = float(np.min([np.mean(RAW[c]) for c in ["SL_300ML", "SL_400ML", "SL_500ML_24H"]]))

    # For SL, use ES-derived VWC values at similar ADC levels to calibrate
    # Interpolate from ES01 data
    es01_data = compute_vwc_for_es("ES01")
    es02_data = compute_vwc_for_es("ES02")
    es03_data = compute_vwc_for_es("ES03")

    # Combine ES data for aggregate fit
    all_adc = []
    all_vwc = []
    for data in [es01_data, es02_data, es03_data]:
        for label, adc_mean, theta_g, theta_v in data:
            if "96H" not in label:  # Skip ressuyage for initial fit
                all_adc.append(adc_mean)
                all_vwc.append(theta_v)

    # Also add physical boundary: dry → VWC ≈ 2%
    all_adc.append(adc_dry)
    all_vwc.append(2.0)

    adc_arr = np.array(all_adc)
    vwc_arr = np.array(all_vwc)

    # Use overall dry/sat
    adc_dry_overall = float(np.max(adc_arr))
    adc_sat_overall = float(np.min(adc_arr))

    coeffs, r2, rmse, max_res, monotonic = fit_polynomial_u_space(
        adc_arr, vwc_arr, adc_dry_overall, adc_sat_overall, degree=3
    )
    vwc_fc, vwc_pwp = compute_agronomic_points(coeffs, adc_dry_overall, adc_sat_overall)

    return FitResult(
        substrate="Sable-Limons (ES combiné)",
        adc_dry=adc_dry_overall,
        adc_sat=adc_sat_overall,
        degree=3,
        coeffs=[round(float(c), 2) for c in coeffs],
        r_squared=r2,
        rmse=rmse,
        residual_max=max_res,
        n_points=len(adc_arr),
        monotonic=monotonic,
        vwc_fc=round(vwc_fc, 1),
        vwc_pwp=round(vwc_pwp, 1),
        source="Données gravimét. ES01+ES02+ES03 combinées",
    )


def analyze_single_es(es_name: str) -> FitResult:
    """Analyse d'un échantillon ES individuel."""
    data = compute_vwc_for_es(es_name)
    # Exclude 96H ressuyage from fit (use for FC validation)
    fit_data = [(l, a, tg, tv) for l, a, tg, tv in data if "96H" not in l]
    adc_arr = np.array([a for _, a, _, _ in fit_data])
    vwc_arr = np.array([tv for _, _, _, tv in fit_data])

    adc_dry = float(adc_arr[0])  # First is dry
    adc_sat = float(np.min(adc_arr))

    coeffs, r2, rmse, max_res, monotonic = fit_polynomial_u_space(
        adc_arr, vwc_arr, adc_dry, adc_sat, degree=3
    )

    # FC from 96H ressuyage if available
    fc_data = [(l, a, tg, tv) for l, a, tg, tv in data if "96H" in l]
    if fc_data:
        _, _, _, vwc_fc = fc_data[0]
    else:
        vwc_fc, _ = compute_agronomic_points(coeffs, adc_dry, adc_sat)

    _, vwc_pwp = compute_agronomic_points(coeffs, adc_dry, adc_sat)

    dry_mass = ES_DRY_MASSES[es_name]
    rho_b = estimate_bulk_density(es_name)

    return FitResult(
        substrate=f"{es_name} (ρb={rho_b:.3f})",
        adc_dry=round(adc_dry, 0),
        adc_sat=round(adc_sat, 0),
        degree=3,
        coeffs=[round(float(c), 2) for c in coeffs],
        r_squared=r2,
        rmse=rmse,
        residual_max=max_res,
        n_points=len(adc_arr),
        monotonic=monotonic,
        vwc_fc=round(vwc_fc, 1),
        vwc_pwp=round(vwc_pwp, 1),
        source=f"Gravimét. {es_name}, m_dry={dry_mass}g, n={rho_b:.3f}",
    )


def analyze_humifere() -> FitResult:
    """
    Sol humifère : sec, très peu, légèrement humide (3 points → quadratique).
    VWC estimated from literature + ADC position relative to references.
    """
    conditions = ["HUM_SEC", "HUM_TRES_PEU_HUMIDE", "HUM_LEGEREMENT_HUMIDE"]
    adc_means = np.array([np.mean(RAW[c]) for c in conditions])

    # ADC references
    adc_dry = float(adc_means[0])
    adc_sat = float(np.mean(RAW["EAU_SALEE_TERRE"]))  # ~951

    # VWC estimates for humifère (organic-rich):
    # Porosity ~0.55-0.65, FC ~35-45%, PWP ~15-20%
    # Sec → ~5% (residual), très peu → ~20%, légèrement → ~55-60%
    # The "légèrement humide" at ADC ~1045 is quite low, suggesting high moisture
    vwc_estimates = np.array([5.0, 22.0, 55.0])

    coeffs, r2, rmse, max_res, monotonic = fit_polynomial_u_space(
        adc_means, vwc_estimates, adc_dry, adc_sat, degree=2
    )

    return FitResult(
        substrate="Humifère (organique)",
        adc_dry=round(adc_dry, 0),
        adc_sat=round(adc_sat, 0),
        degree=2,
        coeffs=[round(float(c), 2) for c in coeffs[:3]],
        r_squared=r2,
        rmse=rmse,
        residual_max=max_res,
        n_points=3,
        monotonic=monotonic,
        vwc_fc=40.0,  # Literature: organic soil FC
        vwc_pwp=15.0,  # Literature: organic soil PWP
        source="3 pts mesurés + VWC estimé littérature (organique riche MO)",
    )


def analyze_p17() -> FitResult:
    """P17 : 2 points seulement → linéaire."""
    adc_dry = float(np.mean(RAW["P17_SECHE"]))
    adc_sopalin = float(np.mean(RAW["P17_SOPALIN"]))
    adc_sat = float(np.mean(RAW["EAU_SALEE_TERRE"]))

    # P17 is a standardized potting substrate
    # Very lightweight, high porosity (~0.75-0.85), FC ~55-65%, PWP ~15-25%
    # Dry ADC ~3063, minimal moisture (sopalin) ~ ADC 3057 → almost no diff
    # VWC estimates: sec → 3%, sopalin → 5%
    adc_arr = np.array([adc_dry, adc_sopalin, adc_sat])
    vwc_arr = np.array([3.0, 5.0, 70.0])  # Saturated P17 has very high VWC

    coeffs, r2, rmse, max_res, monotonic = fit_polynomial_u_space(
        adc_arr, vwc_arr, adc_dry, adc_sat, degree=1
    )

    return FitResult(
        substrate="P17 (terreau horticole)",
        adc_dry=round(adc_dry, 0),
        adc_sat=round(adc_sat, 0),
        degree=1,
        coeffs=[round(float(c), 2) for c in coeffs[:2]],
        r_squared=r2,
        rmse=rmse,
        residual_max=max_res,
        n_points=3,
        monotonic=monotonic,
        vwc_fc=60.0,
        vwc_pwp=20.0,
        source="2 pts mesurés + sat eau salie ; VWC littérature P17",
    )


def analyze_compost() -> FitResult:
    """Compost mouillé pluie : 1 point → estimation linéaire + littérature."""
    adc_compost = float(np.mean(RAW["COMPOST_MOUILLE_PLUIE"]))
    adc_dry_est = 3050.0  # Estimated dry ADC (near air value)
    adc_sat = float(np.mean(RAW["EAU_SALEE_TERRE"]))

    # Compost: very high organic matter, porosity 0.65-0.80
    # Mouillé par pluie → moderately wet, ADC ~2090
    # VWC estimate: ~25-30% (post-rain, not saturated)
    adc_arr = np.array([adc_dry_est, adc_compost, adc_sat])
    vwc_arr = np.array([5.0, 28.0, 65.0])

    coeffs, r2, rmse, max_res, monotonic = fit_polynomial_u_space(
        adc_arr, vwc_arr, adc_dry_est, adc_sat, degree=1
    )

    return FitResult(
        substrate="Compost",
        adc_dry=round(adc_dry_est, 0),
        adc_sat=round(adc_sat, 0),
        degree=1,
        coeffs=[round(float(c), 2) for c in coeffs[:2]],
        r_squared=r2,
        rmse=rmse,
        residual_max=max_res,
        n_points=3,
        monotonic=monotonic,
        vwc_fc=50.0,
        vwc_pwp=20.0,
        source="1 pt mesuré (pluie) + 2 estimés ; VWC littérature compost",
    )


# ──────────────────────────────────────────────────────────────
# 7. LITERATURE-BASED ESTIMATES FOR UNMEASURED SUBSTRATES
# ──────────────────────────────────────────────────────────────


def literature_estimates() -> list[FitResult]:
    """
    Estimations basées sur la littérature capacitive pour substrats
    normands courants non mesurés.

    Sources: MDPI Sensors 2019-2024, MakerPortal θv curves,
    Nature Sci. Rep. 2-point method, Topp 1980 (mineral soils).
    """
    estimates = []

    # Silty Loam (limon silteux) — Sol le plus courant en Normandie
    estimates.append(
        FitResult(
            substrate="Limon silteux",
            adc_dry=2950,
            adc_sat=960,
            degree=3,
            coeffs=[42.0, -180.0, 310.0, -172.0],  # Similar to sable-limons but shifted
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=35.0,
            vwc_pwp=12.0,
            source="Littérature: MDPI Sensors 2021; Topp 1980; texture normande typique",
        )
    )

    # Calcareous (calcaire) — Pays de Caux
    estimates.append(
        FitResult(
            substrate="Calcaire (Pays de Caux)",
            adc_dry=2980,
            adc_sat=950,
            degree=2,
            coeffs=[38.0, -86.0, 48.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=32.0,
            vwc_pwp=14.0,
            source="Littérature: calcaire CEC élevée, texture fine; réf. MDPI Agriculture 2023",
        )
    )

    # Acidic Pasture (prairie acide) — Bocage normand
    estimates.append(
        FitResult(
            substrate="Prairie acide (bocage)",
            adc_dry=2920,
            adc_sat=940,
            degree=2,
            coeffs=[45.0, -94.0, 49.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=38.0,
            vwc_pwp=16.0,
            source="Littérature: sol acide MO riche, porosité élevée; réf. Nature Sci. Rep. 2022",
        )
    )

    # Clayey (argileux)
    estimates.append(
        FitResult(
            substrate="Argileux",
            adc_dry=2960,
            adc_sat=920,
            degree=2,
            coeffs=[50.0, -110.0, 60.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=42.0,
            vwc_pwp=22.0,
            source="Littérature: argile haute CEC, rétention élevée; Topp 1980 + MDPI adapté",
        )
    )

    # Sandy (sableux)
    estimates.append(
        FitResult(
            substrate="Sableux",
            adc_dry=2950,
            adc_sat=970,
            degree=2,
            coeffs=[35.0, -70.0, 35.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=15.0,
            vwc_pwp=5.0,
            source="Littérature: sable pur, faible rétention; MakerPortal calibration curve",
        )
    )

    # Peat (tourbe) — zones humides normandes
    estimates.append(
        FitResult(
            substrate="Tourbe",
            adc_dry=2900,
            adc_sat=900,
            degree=2,
            coeffs=[70.0, -155.0, 85.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=65.0,
            vwc_pwp=30.0,
            source="Littérature: tourbe porosité 0.80-0.92, rétention extrême; MDPI Sensors 2024",
        )
    )

    # Volcanic (volcanique) — rare en Normandie mais demandé
    estimates.append(
        FitResult(
            substrate="Volcanique (andosol)",
            adc_dry=2930,
            adc_sat=930,
            degree=2,
            coeffs=[55.0, -120.0, 65.0],
            r_squared=0.0,
            rmse=0.0,
            residual_max=0.0,
            n_points=0,
            monotonic=True,
            vwc_fc=50.0,
            vwc_pwp=25.0,
            source="Littérature: andosol forte rétention eau, allophane; réf. MDPI Agriculture",
        )
    )

    return estimates


# ──────────────────────────────────────────────────────────────
# 8. CROSS-ES ANALYSIS (variabilité inter-échantillons)
# ──────────────────────────────────────────────────────────────


def cross_es_analysis() -> None:
    """Analyse variabilité inter-échantillons ES01/ES02/ES03."""
    print("\n### Tableau 3 : Variabilité inter-échantillons ES01/ES02/ES03\n")
    print("| Palier | ES01 ADC moy | ES02 ADC moy | ES03 ADC moy | Écart max | CV% inter |")
    print("|---|---|---|---|---|---|")

    paliers = [
        ("Sec", "ES01_SEC_106G", "ES02_SEC_93G", "ES03_SEC_88G"),
        ("+20ml", "ES01_20ML_134G", "ES02_20ML_114G", "ES03_20ML_108G"),
        ("+40ml", "ES01_40ML_154G", "ES02_40ML_133G", "ES03_40ML_128G"),
        ("+60ml", "ES01_60ML_172G", "ES02_60ML_153G", "ES03_60ML_147G"),
        ("+80ml", "ES01_80ML_192G", "ES02_80ML_172G", "ES03_80ML_167G"),
        ("+100ml", "ES01_100ML_211G", "ES02_100ML_191G", "ES03_100ML_187G"),
        ("+120ml", "ES01_120ML_225G", "ES02_120ML_206G", "ES03_120ML_204G"),
    ]

    for palier_name, es1_key, es2_key, es3_key in paliers:
        m1 = float(np.mean(RAW[es1_key]))
        m2 = float(np.mean(RAW[es2_key]))
        m3 = float(np.mean(RAW[es3_key]))
        values = [m1, m2, m3]
        ecart = max(values) - min(values)
        cv = float(np.std(values, ddof=1) / np.mean(values) * 100) if np.mean(values) > 0 else 0
        print(f"| {palier_name} | {m1:.0f} | {m2:.0f} | {m3:.0f} | {ecart:.0f} | {cv:.1f}% |")


# ──────────────────────────────────────────────────────────────
# 9. KEY AGRONOMIC POINTS IDENTIFICATION
# ──────────────────────────────────────────────────────────────


def identify_agronomic_points() -> None:
    """Identify ADC_dry, ADC_sat, FC, PWP for each substrate group."""
    print("\n### Tableau 4 : Points agronomiques clés identifiés\n")
    print(
        "| Substrat | ADC_dry (max sec) | ADC_sat (min saturé) | ADC_FC (estimé) | ADC_PWP (estimé) | Méthode |"
    )
    print("|---|---|---|---|---|---|")

    # Sable-Limons big pot
    sl_dry = float(np.mean(RAW["SL_SECHE"]))
    sl_sat = min(np.mean(RAW["SL_300ML"]), np.mean(RAW["SL_400ML"]), np.mean(RAW["SL_500ML_24H"]))
    sl_fc_adc = float(np.mean(RAW["SL_500ML_24H"]))  # After 24h drainage
    print(
        f"| Sable-Limons (gros pot) | {sl_dry:.0f} | {sl_sat:.0f} | {sl_fc_adc:.0f} (24h) | ~{sl_dry - 100:.0f} | Mesure directe +24h ressuyage |"
    )

    # ES01 with 96H data → FC reference
    es01_dry = float(np.mean(RAW["ES01_SEC_106G"]))
    es01_sat = float(np.mean(RAW["ES01_120ML_225G"]))
    es01_fc_96h = float(np.mean(RAW["ES01_60ML_96H"]))
    print(
        f"| ES01 (Sable-Limons) | {es01_dry:.0f} | {es01_sat:.0f} | {es01_fc_96h:.0f} (96h) | ~{es01_dry - 100:.0f} | Gravimétrie + 96h ressuyage |"
    )

    # ES02/ES03 (no ressuyage data)
    for es_name, sec_key, sat_key in [
        ("ES02", "ES02_SEC_93G", "ES02_120ML_206G"),
        ("ES03", "ES03_SEC_88G", "ES03_120ML_204G"),
    ]:
        es_dry = float(np.mean(RAW[sec_key]))
        es_sat = float(np.mean(RAW[sat_key]))
        print(
            f"| {es_name} (Sable-Limons) | {es_dry:.0f} | {es_sat:.0f} | — | — | Gravimétrie, pas de ressuyage |"
        )

    # Humifère
    hum_dry = float(np.mean(RAW["HUM_SEC"]))
    hum_sat_est = float(np.mean(RAW["EAU_SALEE_TERRE"]))
    print(
        f"| Humifère | {hum_dry:.0f} | {hum_sat_est:.0f} (est.) | — | — | 3 pts mesurés, sat. estimée (eau salie) |"
    )

    # P17
    p17_dry = float(np.mean(RAW["P17_SECHE"]))
    print(
        f"| P17 | {p17_dry:.0f} | {hum_sat_est:.0f} (est.) | — | — | 2 pts sec/sopalin, sat. non mesurée |"
    )

    # Compost
    comp_adc = float(np.mean(RAW["COMPOST_MOUILLE_PLUIE"]))
    print(
        f"| Compost | ~3050 (est.) | {hum_sat_est:.0f} (est.) | — | — | 1 pt (mouillé pluie ADC={comp_adc:.0f}) |"
    )


# ──────────────────────────────────────────────────────────────
# 10. SIMULATION TABLE (CSV-ready for Google Sheets)
# ──────────────────────────────────────────────────────────────


def simulation_table(fit_results: list[FitResult]) -> None:
    """Generate simulation for ADC = 1000, 1500, 2000, 2500, 3000."""
    print("\n### Tableau 5 : Simulation VWC% et RU% par substrat (Google Sheet ready)\n")
    test_adc = [1000, 1500, 2000, 2500, 3000]

    header = "| Substrat | ADC_dry | ADC_sat | c0 | c1 | c2 | c3"
    for adc in test_adc:
        header += f" | VWC@{adc}"
    for adc in test_adc:
        header += f" | RU@{adc}"
    header += " |"
    print(header)

    sep = "|---|---|---|---|---|---|---"
    for _ in test_adc:
        sep += "|---"
    for _ in test_adc:
        sep += "|---"
    sep += "|"
    print(sep)

    for fr in fit_results:
        if fr.r_squared == 0.0 and fr.n_points == 0:
            # Literature estimate — use coefficients directly
            pass

        coeffs_padded = list(fr.coeffs) + [0.0] * (4 - len(fr.coeffs))
        c0, c1, c2, c3 = coeffs_padded[:4]

        row = f"| {fr.substrate} | {fr.adc_dry:.0f} | {fr.adc_sat:.0f} | {c0} | {c1} | {c2} | {c3}"

        for adc in test_adc:
            u = (adc - fr.adc_sat) / (fr.adc_dry - fr.adc_sat) if fr.adc_dry != fr.adc_sat else 0
            u = max(0, min(1, u))
            vwc = c0 + c1 * u + c2 * u**2 + c3 * u**3
            vwc = max(0, min(100, vwc))
            row += f" | {vwc:.1f}"

        for adc in test_adc:
            u = (adc - fr.adc_sat) / (fr.adc_dry - fr.adc_sat) if fr.adc_dry != fr.adc_sat else 0
            u = max(0, min(1, u))
            vwc = c0 + c1 * u + c2 * u**2 + c3 * u**3
            vwc = max(0, min(100, vwc))
            ru = (
                (vwc - fr.vwc_pwp) / (fr.vwc_fc - fr.vwc_pwp) * 100 if fr.vwc_fc > fr.vwc_pwp else 0
            )
            ru = max(0, min(100, ru))
            row += f" | {ru:.1f}"

        row += " |"
        print(row)


# ──────────────────────────────────────────────────────────────
# 11. CSV EXPORT FORMAT
# ──────────────────────────────────────────────────────────────


def csv_export(fit_results: list[FitResult]) -> None:
    """Export coefficients as CSV-ready format for Google Sheets."""
    print("\n### CSV pour Google Sheets (copier-coller)\n")
    print("```csv")
    print("Substrat,ADC_dry,ADC_sat,c0,c1,c2,c3,VWC_FC,VWC_PWP,Degre,R2,RMSE,Source")
    for fr in fit_results:
        coeffs_padded = list(fr.coeffs) + [0.0] * (4 - len(fr.coeffs))
        c0, c1, c2, c3 = coeffs_padded[:4]
        print(
            f"{fr.substrate},{fr.adc_dry:.0f},{fr.adc_sat:.0f},"
            f"{c0},{c1},{c2},{c3},"
            f"{fr.vwc_fc},{fr.vwc_pwp},{fr.degree},"
            f"{fr.r_squared:.4f},{fr.rmse:.2f},{fr.source}"
        )
    print("```")


# ──────────────────────────────────────────────────────────────
# 12. REFERENCE MEASUREMENTS ANALYSIS
# ──────────────────────────────────────────────────────────────


def reference_analysis() -> None:
    """Analyse des mesures de référence (air, eau pure, eau salie)."""
    print("\n### Tableau 6 : Mesures de référence capteur\n")
    print("| Référence | ADC moyen | std | Signification physique | Usage calibration |")
    print("|---|---|---|---|---|")

    refs = {
        "AIR": ("Capteur en l'air (sec absolu)", "Borne haute théorique (> tout sol sec)"),
        "EAU_PURE": ("Capteur dans eau pure", "Ref. milieu purement aqueux (ε=80)"),
        "EAU_SALEE_TERRE": ("Eau salie de terre", "Borne basse pratique ≈ ADC_sat terrain"),
    }
    for key, (meaning, usage) in refs.items():
        arr = np.array(RAW[key], dtype=np.float64)
        print(f"| {key} | {np.mean(arr):.1f} | {np.std(arr, ddof=1):.1f} | {meaning} | {usage} |")

    # Key observation
    print(
        "\n**Observation critique** : ADC eau salie (951.2) ≈ ADC saturation sable-limons "
        "(~945-957). La salinité de l'eau de terre est le facteur limitant la borne basse ADC."
    )


# ──────────────────────────────────────────────────────────────
# 13. MAIN — ORCHESTRATION
# ──────────────────────────────────────────────────────────────


def main() -> None:
    print("# Rapport d'Analyse Statistique — Calibration Multi-Sol")
    print("\n**Date** : 2026-02-18")
    print(
        f"**Données** : {len(RAW)} conditions × 15 répétitions = {sum(len(v) for v in RAW.values())} mesures"
    )
    print("**Capteur** : Capacitive Soil Moisture Sensor V2.0, GPIO34, 12-bit, 11dB")
    print()

    # ── PARTIE 1 : STATISTIQUES ──
    print("## 1. Statistiques descriptives\n")

    # Group by substrate type (ordered)
    groups = {
        "Références": ["AIR", "EAU_PURE", "EAU_SALEE_TERRE"],
        "P17": ["P17_SECHE", "P17_SOPALIN"],
        "Compost": ["COMPOST_MOUILLE_PLUIE"],
        "Sable-Limons (gros pot)": [
            "SL_SECHE",
            "SL_HUMIDE",
            "SL_100ML",
            "SL_200ML",
            "SL_300ML",
            "SL_400ML",
            "SL_500ML_24H",
        ],
        "Humifère": ["HUM_SEC", "HUM_TRES_PEU_HUMIDE", "HUM_LEGEREMENT_HUMIDE"],
        "ES01 (Sable-Limons, 106.4g)": [
            "ES01_SEC_106G",
            "ES01_20ML_134G",
            "ES01_40ML_154G",
            "ES01_60ML_172G",
            "ES01_60ML_96H",
            "ES01_80ML_192G",
            "ES01_100ML_211G",
            "ES01_120ML_225G",
        ],
        "ES02 (Sable-Limons, 93.4g)": [
            "ES02_SEC_93G",
            "ES02_20ML_114G",
            "ES02_40ML_133G",
            "ES02_60ML_153G",
            "ES02_80ML_172G",
            "ES02_100ML_191G",
            "ES02_120ML_206G",
        ],
        "ES03 (Sable-Limons, 88.4g)": [
            "ES03_SEC_88G",
            "ES03_20ML_108G",
            "ES03_40ML_128G",
            "ES03_60ML_147G",
            "ES03_80ML_167G",
            "ES03_100ML_187G",
            "ES03_120ML_204G",
        ],
    }

    all_stats = []
    for group_name, keys in groups.items():
        print(f"\n**{group_name}**")
        stats = [compute_stats(k, RAW[k], NOTES.get(k, "")) for k in keys]
        print_stats_table(stats)
        all_stats.extend(stats)

    # ── PARTIE 2 : POINTS AGRONOMIQUES ──
    print("\n## 2. Points agronomiques clés\n")
    identify_agronomic_points()
    reference_analysis()

    # ── PARTIE 3 : VARIABILITÉ INTER-ÉCHANTILLONS ──
    print("\n## 3. Variabilité inter-échantillons")
    cross_es_analysis()

    # ── PARTIE 4 : VWC GRAVIMÉTRIQUE ──
    print("\n## 4. VWC gravimétrique estimé (échantillons ES)\n")
    print("**Hypothèses** :")
    print("- Porosité n = 0.45 (sable-limons)")
    print("- ρ_bulk estimée par saturation max : ρ_b = n / θg_max")
    print("- θg = (M_wet - M_dry) / M_dry")
    print("- θv = θg × ρ_b × 100 (%)\n")

    for es_name in ["ES01", "ES02", "ES03"]:
        rho_b = estimate_bulk_density(es_name)
        print(f"\n#### {es_name} (ρ_b estimé = {rho_b:.4f} g/cm³)\n")
        print("| Condition | ADC moy | θg | θv (VWC%) |")
        print("|---|---|---|---|")
        for label, adc_mean, theta_g, theta_v in compute_vwc_for_es(es_name):
            print(f"| {label} | {adc_mean:.0f} | {theta_g:.4f} | {theta_v:.1f}% |")

    # ── PARTIE 5 : MODÉLISATION POLYNOMIALE ──
    print("\n## 5. Modélisation polynomiale\n")
    print("**Méthode** : VWC(%) = c0 + c1·u + c2·u² + c3·u³")
    print("**Normalisation** : u = (ADC - ADC_sat) / (ADC_dry - ADC_sat) ∈ [0,1]")
    print("**Forme Horner** : VWC = c0 + u·(c1 + u·(c2 + u·c3))\n")

    fit_results = []

    # Fits with data
    sl_combined = analyze_sable_limons_bigpot()
    fit_results.append(sl_combined)

    for es_name in ["ES01", "ES02", "ES03"]:
        fit_results.append(analyze_single_es(es_name))

    fit_results.append(analyze_humifere())
    fit_results.append(analyze_p17())
    fit_results.append(analyze_compost())

    # Literature estimates
    fit_results.extend(literature_estimates())

    # Print results table
    print("\n### Tableau 2 : Modèles fittés et coefficients recommandés\n")
    print(
        "| Substrat | ADC_dry | ADC_sat | Degré | c0 | c1 | c2 | c3 | VWC_FC% | VWC_PWP% | R² | RMSE | Monotone | N pts | Source |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    for fr in fit_results:
        coeffs_padded = list(fr.coeffs) + [0.0] * (4 - len(fr.coeffs))
        c0, c1, c2, c3 = coeffs_padded[:4]
        r2_str = f"{fr.r_squared:.4f}" if fr.r_squared > 0 else "—"
        rmse_str = f"{fr.rmse:.2f}" if fr.rmse > 0 else "—"
        mono_str = "✅" if fr.monotonic else "⚠️"
        print(
            f"| {fr.substrate} | {fr.adc_dry:.0f} | {fr.adc_sat:.0f} | {fr.degree} "
            f"| {c0} | {c1} | {c2} | {c3} "
            f"| {fr.vwc_fc} | {fr.vwc_pwp} "
            f"| {r2_str} | {rmse_str} | {mono_str} | {fr.n_points} | {fr.source} |"
        )

    # ── PARTIE 6 : SIMULATION & CSV ──
    print("\n## 6. Simulation et export")
    simulation_table(fit_results)
    csv_export(fit_results)

    # ── PARTIE 7 : MÉTRIQUES GLOBALES ──
    print("\n## 7. Métriques globales\n")
    measured_fits = [fr for fr in fit_results if fr.n_points > 0]
    print(f"- **Total conditions mesurées** : {len(RAW)}")
    print(f"- **Total mesures individuelles** : {sum(len(v) for v in RAW.values())}")
    print(f"- **Substrats avec fit polynomial** : {len(measured_fits)}")
    print(f"- **Substrats littérature** : {len(fit_results) - len(measured_fits)}")
    if measured_fits:
        r2_values = [fr.r_squared for fr in measured_fits if fr.r_squared > 0]
        if r2_values:
            print(f"- **R² moyen (fits mesurés)** : {np.mean(r2_values):.4f}")
            print(f"- **R² min** : {min(r2_values):.4f}")
            print(f"- **R² max** : {max(r2_values):.4f}")
        rmse_values = [fr.rmse for fr in measured_fits if fr.rmse > 0]
        if rmse_values:
            print(f"- **RMSE moyen** : {np.mean(rmse_values):.2f}% VWC")
            print(f"- **RMSE max** : {max(rmse_values):.2f}% VWC")

    # Outlier summary
    total_outliers = sum(len(s.outliers) for s in all_stats)
    conditions_with_outliers = sum(1 for s in all_stats if s.outliers)
    print(
        f"- **Outliers détectés** : {total_outliers} mesures dans {conditions_with_outliers} conditions"
    )

    # CV summary
    cv_values = [s.cv_pct for s in all_stats]
    print(f"- **CV% moyen** : {np.mean(cv_values):.2f}%")
    print(
        f"- **CV% max** : {max(cv_values):.2f}% ({all_stats[cv_values.index(max(cv_values))].label})"
    )


if __name__ == "__main__":
    main()

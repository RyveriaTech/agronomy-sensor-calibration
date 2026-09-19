# ==============================================================================
# Développé par Smail Samy
#
# Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation,
# de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les
# limites permises par la loi applicable, l’auteur décline toute responsabilité pour
# les dommages résultant de son utilisation.
# ==============================================================================

"""Modèle de référence Python — Calibration multi-substrat sonde capacitive sol v2.0.0.

Miroir exact de la logique C++ dans soil_calibration.h (ESP32 firmware).
Extension : 5 substrats → 14 substrats + CUSTOM (16 valeurs enum).

Utilisé pour :
- Valider la mathématique du polynôme cubique normalisé
- Tester les conversions ADC → VWC → %RU hors hardware
- Servir de référence pour recalibration future
- Cross-validation C++ ↔ Python (profils calibrés uniquement)

Données de référence :
- 570 mesures gravimétriques terrain (Normandie, 02/2026)
- 38 conditions x 15 répétitions, 3 emplacements (ES01, ES02, ES03)
- R² moyen = 0.9905, RMSE moyen = 1.40% VWC

Références:
- MDPI Sensors [4]: Polynomial R²=0.89-0.97
- Nature Scientific Reports [15]: Degree-3, R²=0.918-0.983
- Données gravimétriques terrain (Normandie, 02/2026)
"""

from __future__ import annotations

import statistics
from enum import IntEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

# ═══════════════════════════════════════════════════════════════════
# Types et constantes (miroir du C++)
# ═══════════════════════════════════════════════════════════════════

# Seuils de détection déconnexion (identiques à config.h)
SOIL_DISCONNECTED_LOW = 50
SOIL_DISCONNECTED_HIGH = 4090

# Filtrage
SOIL_OVERSAMPLE_COUNT = 16
SOIL_MEDIAN_WINDOW = 7
SOIL_MOVING_AVG_WINDOW = 10
SOIL_OUTLIER_SIGMA = 2.0
SOIL_MIN_VALID_SAMPLES = 4
SOIL_MIN_SAMPLES_FOR_STDEV = 2


class SubstrateType(IntEnum):
    """Types de substrats supportés — 14 substrats + CUSTOM + COUNT.

    Zones :
      [0-3]  Calibrés   : R² ≥ 0.95 ET ≥ 5 points gravimétrie → isCalibrated=true
      [4-6]  Partiels   : < 5 points ou pas de saturation → isCalibrated=false
      [7-13] Littérature : coefficients USDA/ISRIC → isCalibrated=false
      [14]   Custom     : modifiable par l'utilisateur → isCalibrated=false
    """

    # Substrats calibrés (données gravimétriques)
    SABLE_LIMONS_ES = 0  # Combiné 3 ES, 22 pts, R²=0.9751 (DEFAULT)
    ES01 = 1  # ES01 individuel, 8 pts, R²=0.9779
    ES02 = 2  # ES02 individuel, 7 pts, R²=0.9948
    ES03 = 3  # ES03 individuel, 7 pts, R²=0.9937

    # Substrats partiellement calibrés
    HUMIFERE = 4  # 3 pts, pas de saturation
    P17 = 5  # 2 pts quasi-identiques
    COMPOST = 6  # 1 pt sec uniquement

    # Substrats littérature
    SILTY_LOAM = 7  # Limon silteux
    CALCAREOUS = 8  # Sol calcaire
    ACIDIC_PASTURE = 9  # Prairie acide
    CLAYEY = 10  # Sol argileux
    SANDY = 11  # Sol sableux
    PEAT = 12  # Tourbe
    VOLCANIC = 13  # Sol volcanique

    # Profil utilisateur
    CUSTOM = 14

    # Nombre total (ne pas utiliser comme substrat)
    COUNT = 15


# ═══════════════════════════════════════════════════════════════════
# Modèle Pydantic — CalibrationProfile
# ═══════════════════════════════════════════════════════════════════

# Types réutilisables
NonEmptyStr = Annotated[str, Field(min_length=1)]
AdcValue = Annotated[int, Field(ge=0, le=4095)]
VwcPercent = Annotated[float, Field(ge=0.0)]


class CalibrationProfile(BaseModel):
    """Profil de calibration d'un substrat.

    Le polynôme cubique normalisé s'exprime :
      u = (ADC - adc_sat) / (adc_dry - adc_sat)   ∈ [0, 1]
      VWC% = c0 + c1·u + c2·u² + c3·u³   (forme de Horner)

    Le % Réserve Utile :
      %RU = (VWC - vwc_pwp) / (vwc_fc - vwc_pwp) * 100, clampé [0, 100]
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        populate_by_name=True,
        alias_generator=to_camel,
    )

    # Identification
    substrate_type: SubstrateType
    name: NonEmptyStr

    # Points de référence ADC
    adc_dry: AdcValue  # ADC sol sec (borne haute)
    adc_sat: AdcValue  # ADC sol saturé (borne basse)

    # Coefficients polynôme cubique normalisé
    c0: float  # Intercept (≈ VWC à saturation)
    c1: float  # Coefficient linéaire
    c2: float  # Coefficient quadratique
    c3: float  # Coefficient cubique

    # Seuils agronomiques (en % VWC)
    vwc_fc: VwcPercent  # Capacité au champ
    vwc_pwp: VwcPercent  # Point de flétrissement permanent

    # Flag de validité
    is_calibrated: bool  # true ssi R² ≥ 0.95 ET ≥ 5 points

    @model_validator(mode="after")
    def validate_adc_order(self) -> CalibrationProfile:
        """ADC sec doit être > ADC saturé."""
        if self.adc_dry <= self.adc_sat:
            msg = f"adc_dry ({self.adc_dry}) doit être > adc_sat ({self.adc_sat})"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_agronomic_thresholds(self) -> CalibrationProfile:
        """FC doit être > PWP > 0."""
        if self.vwc_fc <= self.vwc_pwp:
            msg = f"vwc_fc ({self.vwc_fc}) doit être > vwc_pwp ({self.vwc_pwp})"
            raise ValueError(msg)
        if self.vwc_pwp <= 0:
            msg = f"vwc_pwp ({self.vwc_pwp}) doit être > 0"
            raise ValueError(msg)
        return self


# ═══════════════════════════════════════════════════════════════════
# 15 profils par défaut (miroir exact du C++)
# ═══════════════════════════════════════════════════════════════════

PROFILE_SABLE_LIMONS_ES = CalibrationProfile(
    substrate_type=SubstrateType.SABLE_LIMONS_ES,
    name="SableLimES",
    adc_dry=2943,
    adc_sat=935,
    c0=43.32,
    c1=-128.39,
    c2=225.88,
    c3=-139.75,
    vwc_fc=42.0,  # Recalibré (était 28.7) — FC réaliste substrat léger ρb≈0.38
    vwc_pwp=5.0,  # Recalibré (était 11.6) — PWP réaliste substrat sableux-limoneux
    is_calibrated=True,
)

PROFILE_ES01 = CalibrationProfile(
    substrate_type=SubstrateType.ES01,
    name="ES01",
    adc_dry=2939,
    adc_sat=935,
    c0=41.29,
    c1=-100.47,
    c2=149.42,
    c3=-90.53,
    vwc_fc=25.0,
    vwc_pwp=8.3,
    is_calibrated=True,
)

PROFILE_ES02 = CalibrationProfile(
    substrate_type=SubstrateType.ES02,
    name="ES02",
    adc_dry=2928,
    adc_sat=947,
    c0=44.17,
    c1=-124.50,
    c2=242.34,
    c3=-161.01,
    vwc_fc=30.4,
    vwc_pwp=14.6,
    is_calibrated=True,
)

PROFILE_ES03 = CalibrationProfile(
    substrate_type=SubstrateType.ES03,
    name="ES03",
    adc_dry=2943,
    adc_sat=942,
    c0=44.36,
    c1=-162.32,
    c2=302.97,
    c3=-183.79,
    vwc_fc=26.2,
    vwc_pwp=12.4,
    is_calibrated=True,
)

PROFILE_HUMIFERE = CalibrationProfile(
    substrate_type=SubstrateType.HUMIFERE,
    name="Humifere",
    adc_dry=2523,
    adc_sat=951,
    c0=57.58,
    c1=-41.55,
    c2=-11.03,
    c3=0.0,
    vwc_fc=40.0,
    vwc_pwp=15.0,
    is_calibrated=False,
)

PROFILE_P17 = CalibrationProfile(
    substrate_type=SubstrateType.P17,
    name="P17",
    adc_dry=3063,
    adc_sat=951,
    c0=70.00,
    c1=-66.03,
    c2=0.0,
    c3=0.0,
    vwc_fc=60.0,
    vwc_pwp=20.0,
    is_calibrated=False,
)

PROFILE_COMPOST = CalibrationProfile(
    substrate_type=SubstrateType.COMPOST,
    name="Compost",
    adc_dry=3050,
    adc_sat=951,
    c0=63.64,
    c1=-60.25,
    c2=0.0,
    c3=0.0,
    vwc_fc=50.0,
    vwc_pwp=20.0,
    is_calibrated=False,
)

PROFILE_SILTY_LOAM = CalibrationProfile(
    substrate_type=SubstrateType.SILTY_LOAM,
    name="SiltyLoam",
    adc_dry=2950,
    adc_sat=960,
    c0=42.0,
    c1=-180.0,
    c2=310.0,
    c3=-172.0,
    vwc_fc=27.0,
    vwc_pwp=12.0,
    is_calibrated=False,
)

PROFILE_CALCAREOUS = CalibrationProfile(
    substrate_type=SubstrateType.CALCAREOUS,
    name="Calcareous",
    adc_dry=2980,
    adc_sat=950,
    c0=38.0,
    c1=-86.0,
    c2=48.0,
    c3=0.0,
    vwc_fc=32.0,
    vwc_pwp=14.0,
    is_calibrated=False,
)

PROFILE_ACIDIC_PASTURE = CalibrationProfile(
    substrate_type=SubstrateType.ACIDIC_PASTURE,
    name="AcidicPast",
    adc_dry=2920,
    adc_sat=940,
    c0=45.0,
    c1=-94.0,
    c2=49.0,
    c3=0.0,
    vwc_fc=35.0,
    vwc_pwp=15.0,
    is_calibrated=False,
)

PROFILE_CLAYEY = CalibrationProfile(
    substrate_type=SubstrateType.CLAYEY,
    name="Clayey",
    adc_dry=2960,
    adc_sat=920,
    c0=50.0,
    c1=-110.0,
    c2=60.0,
    c3=0.0,
    vwc_fc=42.0,
    vwc_pwp=20.0,
    is_calibrated=False,
)

PROFILE_SANDY = CalibrationProfile(
    substrate_type=SubstrateType.SANDY,
    name="Sandy",
    adc_dry=2950,
    adc_sat=970,
    c0=35.0,
    c1=-70.0,
    c2=35.0,
    c3=0.0,
    vwc_fc=15.0,
    vwc_pwp=5.0,
    is_calibrated=False,
)

PROFILE_PEAT = CalibrationProfile(
    substrate_type=SubstrateType.PEAT,
    name="Peat",
    adc_dry=2900,
    adc_sat=900,
    c0=70.0,
    c1=-155.0,
    c2=85.0,
    c3=0.0,
    vwc_fc=65.0,
    vwc_pwp=30.0,
    is_calibrated=False,
)

PROFILE_VOLCANIC = CalibrationProfile(
    substrate_type=SubstrateType.VOLCANIC,
    name="Volcanic",
    adc_dry=2930,
    adc_sat=930,
    c0=55.0,
    c1=-120.0,
    c2=65.0,
    c3=0.0,
    vwc_fc=50.0,
    vwc_pwp=25.0,
    is_calibrated=False,
)

PROFILE_CUSTOM = CalibrationProfile(
    substrate_type=SubstrateType.CUSTOM,
    name="Custom",
    adc_dry=3000,
    adc_sat=950,
    c0=40.0,
    c1=-40.0,
    c2=0.0,
    c3=0.0,
    vwc_fc=25.0,
    vwc_pwp=10.0,
    is_calibrated=False,
)

# Dictionnaire d'accès rapide par SubstrateType
DEFAULT_PROFILES: dict[SubstrateType, CalibrationProfile] = {
    SubstrateType.SABLE_LIMONS_ES: PROFILE_SABLE_LIMONS_ES,
    SubstrateType.ES01: PROFILE_ES01,
    SubstrateType.ES02: PROFILE_ES02,
    SubstrateType.ES03: PROFILE_ES03,
    SubstrateType.HUMIFERE: PROFILE_HUMIFERE,
    SubstrateType.P17: PROFILE_P17,
    SubstrateType.COMPOST: PROFILE_COMPOST,
    SubstrateType.SILTY_LOAM: PROFILE_SILTY_LOAM,
    SubstrateType.CALCAREOUS: PROFILE_CALCAREOUS,
    SubstrateType.ACIDIC_PASTURE: PROFILE_ACIDIC_PASTURE,
    SubstrateType.CLAYEY: PROFILE_CLAYEY,
    SubstrateType.SANDY: PROFILE_SANDY,
    SubstrateType.PEAT: PROFILE_PEAT,
    SubstrateType.VOLCANIC: PROFILE_VOLCANIC,
    SubstrateType.CUSTOM: PROFILE_CUSTOM,
}


# ═══════════════════════════════════════════════════════════════════
# Fonctions de conversion (miroir exact du C++)
# ═══════════════════════════════════════════════════════════════════


def adc_to_vwc(adc: int, profile: CalibrationProfile) -> float:
    """Convertit une valeur ADC filtrée en VWC% via polynôme cubique normalisé.

    Args:
        adc: Valeur ADC (0-4095).
        profile: Profil de calibration à utiliser.

    Returns:
        VWC en % (sans clampage, peut être négatif ou > 100 hors plage de calibration).
    """
    adc_range = float(profile.adc_dry - profile.adc_sat)
    if adc_range <= 0:
        return 0.0

    u = float(adc - profile.adc_sat) / adc_range

    # Pas de clampage : u peut sortir de [0, 1] pour refléter l'ADC brut

    # Polynôme cubique (Horner)
    vwc = profile.c0 + u * (profile.c1 + u * (profile.c2 + u * profile.c3))

    return vwc


def vwc_to_available_water(vwc: float, profile: CalibrationProfile) -> float:
    """Convertit VWC% en % Réserve Utile (RU).

    Args:
        vwc: Volumetric Water Content en %.
        profile: Profil avec seuils FC et PWP.

    Returns:
        %RU (sans clampage, peut sortir de [0, 100]).
    """
    awc = profile.vwc_fc - profile.vwc_pwp
    if awc <= 0:
        return 0.0

    ru = (vwc - profile.vwc_pwp) / awc * 100.0

    return ru


# Alias contractuel
vwc_to_ru = vwc_to_available_water


def check_disconnection(adc: int) -> bool:
    """Vérifie si l'ADC indique un capteur déconnecté.

    Args:
        adc: Valeur ADC brute.

    Returns:
        True si ADC ≤ 50 ou ADC ≥ 4090.
    """
    return adc <= SOIL_DISCONNECTED_LOW or adc >= SOIL_DISCONNECTED_HIGH


# ═══════════════════════════════════════════════════════════════════
# Pipeline de filtrage (miroir du C++)
# ═══════════════════════════════════════════════════════════════════


def apply_outlier_rejection(
    samples: list[int],
    sigma: float = SOIL_OUTLIER_SIGMA,
    min_valid: int = SOIL_MIN_VALID_SAMPLES,
) -> float:
    """Rejette les outliers +/-sigma d'un burst de mesures ADC.

    Args:
        samples: Liste de mesures ADC brutes.
        sigma: Nombre de sigma pour le seuil de rejet (défaut: 2.0).
        min_valid: Nombre minimum d'échantillons valides.

    Returns:
        Moyenne des échantillons valides (sans outliers).
    """
    if not samples:
        return 0.0

    mean = statistics.mean(samples)

    if len(samples) < SOIL_MIN_SAMPLES_FOR_STDEV:
        return mean

    std = statistics.pstdev(samples)

    valid = [s for s in samples if abs(s - mean) <= sigma * std]

    if len(valid) < min_valid:
        return mean

    return statistics.mean(valid)


def apply_median_filter(buffer: list[int]) -> int:
    """Applique un filtre médian sur un buffer.

    Args:
        buffer: Liste de valeurs ADC (fenêtre glissante).

    Returns:
        Valeur médiane.
    """
    if not buffer:
        return 0
    sorted_buf = sorted(buffer)
    return sorted_buf[len(sorted_buf) // 2]


def read_soil_pipeline(
    adc_readings: list[int],
    profile: CalibrationProfile,
) -> tuple[float, float, float]:
    """Pipeline complet de lecture sol.

    Simule le pipeline C++ : outlier rejection → médiane → ADC → VWC → RU.

    Args:
        adc_readings: Liste de lectures ADC brutes (oversampling).
        profile: Profil de calibration actif.

    Returns:
        Tuple (filtered_adc, vwc%, ru%).
    """
    # Étape 1: Rejet outliers
    filtered_mean = apply_outlier_rejection(adc_readings)
    filtered_adc = round(filtered_mean)

    # Étape 2: Conversion
    vwc = adc_to_vwc(filtered_adc, profile)
    ru = vwc_to_available_water(vwc, profile)

    return (float(filtered_adc), vwc, ru)


# ═══════════════════════════════════════════════════════════════════
# Classe SoilCalibrator (miroir de la classe C++)
# ═══════════════════════════════════════════════════════════════════


class SoilCalibrator:
    """Calibrateur multi-substrat — miroir Python de la classe C++.

    Gère les 15 profils, le substrat actif, et les conversions.
    """

    def __init__(
        self,
        default_substrate: SubstrateType = SubstrateType.SABLE_LIMONS_ES,
    ) -> None:
        """Initialise le calibrateur avec les 15 profils par défaut.

        Args:
            default_substrate: Substrat actif au démarrage.
        """
        self._profiles: dict[SubstrateType, CalibrationProfile] = dict(DEFAULT_PROFILES)
        self._active_type = default_substrate

    @property
    def active_type(self) -> SubstrateType:
        """Retourne le type de substrat actif."""
        return self._active_type

    @property
    def active_profile(self) -> CalibrationProfile:
        """Retourne le profil de calibration actif."""
        return self._profiles[self._active_type]

    def get_substrate_name(self) -> str:
        """Retourne le nom du substrat actif."""
        return self._profiles[self._active_type].name

    def is_active_profile_calibrated(self) -> bool:
        """Retourne True si le profil actif a des données gravimétriques fiables."""
        return self._profiles[self._active_type].is_calibrated

    def get_profile(self, substrate: SubstrateType) -> CalibrationProfile:
        """Retourne un profil par type de substrat.

        Args:
            substrate: Type de substrat.

        Returns:
            Profil correspondant.

        Raises:
            KeyError: Si le substrat n'existe pas.
        """
        return self._profiles[substrate]

    def set_substrate(self, substrate: SubstrateType) -> bool:
        """Change le substrat actif.

        Args:
            substrate: Nouveau substrat.

        Returns:
            True si changement réussi, False si type invalide.
        """
        if substrate == SubstrateType.COUNT:
            return False
        if substrate not in self._profiles:
            return False
        self._active_type = substrate
        return True

    def name_to_substrate_type(self, name: str) -> SubstrateType | None:
        """Résout un nom de substrat en SubstrateType (case-insensitive).

        Args:
            name: Nom à chercher.

        Returns:
            SubstrateType correspondant, ou None si non trouvé.
        """
        name_lower = name.lower()
        for substrate, profile in self._profiles.items():
            if profile.name.lower() == name_lower:
                return substrate
        return None

    def adc_to_vwc(self, adc: int) -> float:
        """Convertit ADC en VWC% avec le profil actif.

        Args:
            adc: Valeur ADC filtrée.

        Returns:
            VWC%.
        """
        return adc_to_vwc(adc, self.active_profile)

    def vwc_to_ru(self, vwc: float) -> float:
        """Convertit VWC% en %RU avec le profil actif.

        Args:
            vwc: VWC%.

        Returns:
            %RU.
        """
        return vwc_to_available_water(vwc, self.active_profile)

    def is_disconnected(self, adc: int) -> bool:
        """Vérifie si le capteur est déconnecté.

        Args:
            adc: Valeur ADC.

        Returns:
            True si déconnecté.
        """
        return check_disconnection(adc)


# ═══════════════════════════════════════════════════════════════════
# Utilitaires
# ═══════════════════════════════════════════════════════════════════

# Migration NVS v1 → v2 : mapping ancien index → nouvel index
V1_TO_V2_MAPPING: dict[int, SubstrateType] = {
    0: SubstrateType.SABLE_LIMONS_ES,  # SABLE_LIMONS → SABLE_LIMONS_ES
    1: SubstrateType.HUMIFERE,  # index 1 → index 4
    2: SubstrateType.COMPOST,  # index 2 → index 6
    3: SubstrateType.P17,  # index 3 → index 5
    4: SubstrateType.CUSTOM,  # index 4 → index 14
}

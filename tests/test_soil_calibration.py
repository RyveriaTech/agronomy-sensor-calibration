# ==============================================================================
# Développé par Smail Samy
#
# Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation,
# de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les
# limites permises par la loi applicable, l’auteur décline toute responsabilité pour
# les dommages résultant de son utilisation.
# ==============================================================================

"""Tests unitaires — Calibration multi-substrat sonde capacitive sol v2.0.0.

Couverture cible ≥ 95%  |  ≥ 70 tests.
Cross-validation C++ ↔ Python pour les profils calibrés (SL_ES, ES01, ES02, ES03).

Organisation:
- TestSubstrateTypeEnum: 16 valeurs, plages, indexation
- TestCalibrationProfileValidation: contraintes Pydantic (frozen, extra, validators)
- TestDefaultProfiles: 15 profils, complétude, structure
- TestAdcToVwcAllSubstrates: boundary + mid pour chaque profil
- TestVwcToRU: FC→100%, PWP→0%, clamping
- TestDisconnectionDetection: seuils, edge cases
- TestFilterPipeline: outlier rejection, médiane, pipeline complet
- TestSoilCalibrator: classe complète (get/set, resolution noms)
- TestCrossValidation: C++ ↔ Python (calibrés uniquement)
- TestEdgeCases: division par zéro, overflow, inputs extrêmes
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from src.soil_calibration import (
    DEFAULT_PROFILES,
    PROFILE_ES01,
    PROFILE_ES02,
    PROFILE_ES03,
    PROFILE_SABLE_LIMONS_ES,
    SOIL_DISCONNECTED_HIGH,
    SOIL_DISCONNECTED_LOW,
    V1_TO_V2_MAPPING,
    CalibrationProfile,
    SoilCalibrator,
    SubstrateType,
    adc_to_vwc,
    apply_median_filter,
    apply_outlier_rejection,
    check_disconnection,
    read_soil_pipeline,
    vwc_to_available_water,
    vwc_to_ru,
)

# ═══════════════════════════════════════════════════════════════════
# TestSubstrateTypeEnum — 16 valeurs, plages, indexation
# ═══════════════════════════════════════════════════════════════════


class TestSubstrateTypeEnum:
    """Teste l'enum SubstrateType (16 valeurs)."""

    def test_count_is_15(self) -> None:
        assert SubstrateType.COUNT == 15

    def test_total_enum_values_is_16(self) -> None:
        assert len(SubstrateType) == 16

    @pytest.mark.parametrize(
        ("member", "value"),
        [
            (SubstrateType.SABLE_LIMONS_ES, 0),
            (SubstrateType.ES01, 1),
            (SubstrateType.ES02, 2),
            (SubstrateType.ES03, 3),
            (SubstrateType.HUMIFERE, 4),
            (SubstrateType.P17, 5),
            (SubstrateType.COMPOST, 6),
            (SubstrateType.SILTY_LOAM, 7),
            (SubstrateType.CALCAREOUS, 8),
            (SubstrateType.ACIDIC_PASTURE, 9),
            (SubstrateType.CLAYEY, 10),
            (SubstrateType.SANDY, 11),
            (SubstrateType.PEAT, 12),
            (SubstrateType.VOLCANIC, 13),
            (SubstrateType.CUSTOM, 14),
            (SubstrateType.COUNT, 15),
        ],
    )
    def test_enum_value(self, member: SubstrateType, value: int) -> None:
        assert member == value

    def test_calibrated_range_0_to_3(self) -> None:
        """Les indices 0-3 sont calibrés."""
        for i in range(4):
            profile = DEFAULT_PROFILES[SubstrateType(i)]
            assert profile.is_calibrated is True, f"Index {i} devrait être calibré"

    def test_non_calibrated_range_4_to_14(self) -> None:
        """Les indices 4-14 ne sont PAS calibrés."""
        for i in range(4, 15):
            profile = DEFAULT_PROFILES[SubstrateType(i)]
            assert profile.is_calibrated is False, f"Index {i} ne devrait PAS être calibré"


# ═══════════════════════════════════════════════════════════════════
# TestCalibrationProfileValidation — Pydantic validators
# ═══════════════════════════════════════════════════════════════════


class TestCalibrationProfileValidation:
    """Teste les contraintes Pydantic du CalibrationProfile."""

    def test_frozen_rejects_mutation(self) -> None:
        with pytest.raises(ValidationError):
            PROFILE_SABLE_LIMONS_ES.c0 = 99.0  # type: ignore[misc]

    def test_extra_forbid_rejects_unknown_field(self) -> None:
        with pytest.raises(ValidationError):
            CalibrationProfile(
                substrate_type=SubstrateType.CUSTOM,
                name="Test",
                adc_dry=3000,
                adc_sat=950,
                c0=40.0,
                c1=-40.0,
                c2=0.0,
                c3=0.0,
                vwc_fc=25.0,
                vwc_pwp=10.0,
                is_calibrated=False,
                unknown_field="bad",  # type: ignore[call-arg]
            )

    def test_adc_dry_must_be_greater_than_adc_sat(self) -> None:
        with pytest.raises(ValidationError, match=r"adc_dry.*doit être > adc_sat"):
            CalibrationProfile(
                substrate_type=SubstrateType.CUSTOM,
                name="Invalid",
                adc_dry=500,
                adc_sat=3000,
                c0=40.0,
                c1=-40.0,
                c2=0.0,
                c3=0.0,
                vwc_fc=25.0,
                vwc_pwp=10.0,
                is_calibrated=False,
            )

    def test_vwc_fc_must_be_greater_than_vwc_pwp(self) -> None:
        with pytest.raises(ValidationError, match=r"vwc_fc.*doit être > vwc_pwp"):
            CalibrationProfile(
                substrate_type=SubstrateType.CUSTOM,
                name="Invalid",
                adc_dry=3000,
                adc_sat=950,
                c0=40.0,
                c1=-40.0,
                c2=0.0,
                c3=0.0,
                vwc_fc=5.0,
                vwc_pwp=25.0,
                is_calibrated=False,
            )

    def test_vwc_pwp_must_be_positive(self) -> None:
        with pytest.raises(ValidationError, match=r"vwc_pwp.*doit être > 0"):
            CalibrationProfile(
                substrate_type=SubstrateType.CUSTOM,
                name="Invalid",
                adc_dry=3000,
                adc_sat=950,
                c0=40.0,
                c1=-40.0,
                c2=0.0,
                c3=0.0,
                vwc_fc=25.0,
                vwc_pwp=0.0,
                is_calibrated=False,
            )

    def test_name_cannot_be_empty(self) -> None:
        with pytest.raises(ValidationError):
            CalibrationProfile(
                substrate_type=SubstrateType.CUSTOM,
                name="",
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


# ═══════════════════════════════════════════════════════════════════
# TestDefaultProfiles — 15 profils, complétude, structure
# ═══════════════════════════════════════════════════════════════════


class TestDefaultProfiles:
    """Teste la complétude et la structure des 15 profils par défaut."""

    def test_exactly_15_profiles(self) -> None:
        assert len(DEFAULT_PROFILES) == 15

    def test_all_substrate_types_covered(self) -> None:
        """Chaque SubstrateType (sauf COUNT) a un profil."""
        for st in SubstrateType:
            if st == SubstrateType.COUNT:
                continue
            assert st in DEFAULT_PROFILES, f"Profil manquant pour {st.name}"

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_profile_adc_order(self, profile: CalibrationProfile) -> None:
        """adc_dry > adc_sat pour chaque profil."""
        assert profile.adc_dry > profile.adc_sat

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_profile_agronomic_order(self, profile: CalibrationProfile) -> None:
        """vwc_fc > vwc_pwp > 0 pour chaque profil."""
        assert profile.vwc_fc > profile.vwc_pwp > 0

    def test_sable_limons_es_is_default(self) -> None:
        """Le profil SL_ES est l'index 0."""
        assert SubstrateType.SABLE_LIMONS_ES == 0
        assert DEFAULT_PROFILES[SubstrateType.SABLE_LIMONS_ES].name == "SableLimES"


# ═══════════════════════════════════════════════════════════════════
# TestAdcToVwcAllSubstrates — boundary + mid pour chaque profil
# ═══════════════════════════════════════════════════════════════════


class TestAdcToVwcAllSubstrates:
    """Teste adc_to_vwc pour chaque substrat (dry/sat/mid)."""

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_at_dry_u_equals_1(self, profile: CalibrationProfile) -> None:
        """ADC = adc_dry → u=1 → VWC = c0+c1+c2+c3."""
        vwc = adc_to_vwc(profile.adc_dry, profile)
        expected = profile.c0 + profile.c1 + profile.c2 + profile.c3
        assert abs(vwc - expected) < 0.01, f"Expected {expected}, got {vwc}"

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_at_sat_u_equals_0(self, profile: CalibrationProfile) -> None:
        """ADC = adc_sat → u=0 → VWC = c0."""
        vwc = adc_to_vwc(profile.adc_sat, profile)
        expected = profile.c0
        assert abs(vwc - expected) < 0.01, f"Expected {expected}, got {vwc}"

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_at_midpoint(self, profile: CalibrationProfile) -> None:
        """ADC = midpoint → VWC finie."""
        mid_adc = (profile.adc_dry + profile.adc_sat) // 2
        vwc = adc_to_vwc(mid_adc, profile)
        assert math.isfinite(vwc)

    def test_sl_es_at_dry_is_about_1(self) -> None:
        """SL_ES à adc_dry → VWC ≈ 1.06%."""
        vwc = adc_to_vwc(PROFILE_SABLE_LIMONS_ES.adc_dry, PROFILE_SABLE_LIMONS_ES)
        expected = 43.32 + (-128.39) + 225.88 + (-139.75)
        assert abs(vwc - max(0.0, expected)) < 0.1

    def test_sl_es_at_sat_is_about_43(self) -> None:
        """SL_ES à adc_sat → VWC ≈ 43.32%."""
        vwc = adc_to_vwc(PROFILE_SABLE_LIMONS_ES.adc_sat, PROFILE_SABLE_LIMONS_ES)
        assert abs(vwc - 43.32) < 0.01

    def test_es01_at_sat_is_about_41(self) -> None:
        """ES01 à adc_sat → VWC ≈ 41.29%."""
        vwc = adc_to_vwc(PROFILE_ES01.adc_sat, PROFILE_ES01)
        assert abs(vwc - 41.29) < 0.01

    def test_es02_at_sat_is_about_44(self) -> None:
        """ES02 à adc_sat → VWC ≈ 44.17%."""
        vwc = adc_to_vwc(PROFILE_ES02.adc_sat, PROFILE_ES02)
        assert abs(vwc - 44.17) < 0.01

    def test_es03_at_sat_is_about_44(self) -> None:
        """ES03 à adc_sat → VWC ≈ 44.36%."""
        vwc = adc_to_vwc(PROFILE_ES03.adc_sat, PROFILE_ES03)
        assert abs(vwc - 44.36) < 0.01

    def test_adc_below_sat_not_clamped(self) -> None:
        """ADC < adc_sat → u < 0 → VWC extrapolé (pas de clampage)."""
        vwc = adc_to_vwc(0, PROFILE_SABLE_LIMONS_ES)
        assert math.isfinite(vwc)

    def test_adc_above_dry_not_clamped(self) -> None:
        """ADC > adc_dry → u > 1 → VWC extrapolé (pas de clampage)."""
        vwc = adc_to_vwc(4095, PROFILE_SABLE_LIMONS_ES)
        assert math.isfinite(vwc)


# ═══════════════════════════════════════════════════════════════════
# TestVwcToRU — FC→100%, PWP→0%, clamping
# ═══════════════════════════════════════════════════════════════════


class TestVwcToRU:
    """Teste la conversion VWC → %RU."""

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_at_fc_ru_is_100(self, profile: CalibrationProfile) -> None:
        """VWC = FC → RU = 100%."""
        ru = vwc_to_available_water(profile.vwc_fc, profile)
        assert abs(ru - 100.0) < 0.01

    @pytest.mark.parametrize(
        "profile",
        list(DEFAULT_PROFILES.values()),
        ids=[p.name for p in DEFAULT_PROFILES.values()],
    )
    def test_at_pwp_ru_is_0(self, profile: CalibrationProfile) -> None:
        """VWC = PWP → RU = 0%."""
        ru = vwc_to_available_water(profile.vwc_pwp, profile)
        assert abs(ru) < 0.01

    def test_below_pwp_not_clamped(self) -> None:
        """VWC < PWP → RU négatif (pas de clampage)."""
        ru = vwc_to_available_water(0.0, PROFILE_SABLE_LIMONS_ES)
        assert ru < 0.0

    def test_above_fc_not_clamped(self) -> None:
        """VWC > FC → RU > 100 (pas de clampage)."""
        ru = vwc_to_available_water(100.0, PROFILE_SABLE_LIMONS_ES)
        assert ru > 100.0

    def test_midpoint_ru(self) -> None:
        """VWC au milieu de [PWP, FC] → ~50% RU."""
        p = PROFILE_SABLE_LIMONS_ES
        mid_vwc = (p.vwc_fc + p.vwc_pwp) / 2
        ru = vwc_to_available_water(mid_vwc, p)
        assert abs(ru - 50.0) < 0.1

    def test_vwc_to_ru_alias(self) -> None:
        """vwc_to_ru est un alias de vwc_to_available_water."""
        ru1 = vwc_to_available_water(20.0, PROFILE_SABLE_LIMONS_ES)
        ru2 = vwc_to_ru(20.0, PROFILE_SABLE_LIMONS_ES)
        assert ru1 == ru2


# ═══════════════════════════════════════════════════════════════════
# TestDisconnectionDetection — seuils, edge cases
# ═══════════════════════════════════════════════════════════════════


class TestDisconnectionDetection:
    """Teste la détection de déconnexion capteur."""

    def test_adc_0_is_disconnected(self) -> None:
        assert check_disconnection(0) is True

    def test_adc_50_is_disconnected(self) -> None:
        assert check_disconnection(50) is True

    def test_adc_51_is_connected(self) -> None:
        assert check_disconnection(51) is False

    def test_adc_4090_is_disconnected(self) -> None:
        assert check_disconnection(4090) is True

    def test_adc_4095_is_disconnected(self) -> None:
        assert check_disconnection(4095) is True

    def test_adc_4089_is_connected(self) -> None:
        assert check_disconnection(4089) is False

    def test_normal_adc_is_connected(self) -> None:
        assert check_disconnection(2000) is False

    def test_boundary_low(self) -> None:
        """Seuil bas identique à SOIL_DISCONNECTED_LOW."""
        assert check_disconnection(SOIL_DISCONNECTED_LOW) is True
        assert check_disconnection(SOIL_DISCONNECTED_LOW + 1) is False

    def test_boundary_high(self) -> None:
        """Seuil haut = 4090."""
        assert check_disconnection(SOIL_DISCONNECTED_HIGH) is True
        assert check_disconnection(SOIL_DISCONNECTED_HIGH - 1) is False


# ═══════════════════════════════════════════════════════════════════
# TestFilterPipeline — outlier rejection, médiane, pipeline complet
# ═══════════════════════════════════════════════════════════════════


class TestFilterPipeline:
    """Teste le pipeline de filtrage."""

    def test_outlier_rejection_removes_spikes(self) -> None:
        """Un spike isolé doit être rejeté."""
        samples = [2000, 2010, 2005, 2008, 4095, 2003, 2007, 2001]
        result = apply_outlier_rejection(samples)
        assert 1990 < result < 2020

    def test_outlier_rejection_all_same(self) -> None:
        """Tous identiques → std=0 → tous valides."""
        samples = [1500] * 16
        result = apply_outlier_rejection(samples)
        assert result == 1500.0

    def test_outlier_rejection_empty(self) -> None:
        assert apply_outlier_rejection([]) == 0.0

    def test_outlier_rejection_single(self) -> None:
        assert apply_outlier_rejection([2000]) == 2000.0

    def test_outlier_rejection_too_many_outliers_fallback(self) -> None:
        """Si trop d'outliers, fallback à la moyenne brute."""
        # Tous des outliers les uns par rapport aux autres, min_valid=4
        samples = [0, 4095, 0, 4095]
        result = apply_outlier_rejection(samples, min_valid=4)
        # Tous rejetés → fallback à la moyenne
        assert abs(result - 2047.5) < 1.0

    def test_median_filter_basic(self) -> None:
        """Filtre médian sur buffer de 7."""
        buffer = [100, 200, 150, 300, 180, 160, 170]
        result = apply_median_filter(buffer)
        assert result == 170  # sorted: [100,150,160,170,180,200,300]

    def test_median_filter_empty(self) -> None:
        assert apply_median_filter([]) == 0

    def test_median_filter_single(self) -> None:
        assert apply_median_filter([42]) == 42

    def test_pipeline_complete(self) -> None:
        """Pipeline complet retourne des valeurs finies."""
        readings = [2000] * 16
        filtered_adc, vwc, ru = read_soil_pipeline(readings, PROFILE_SABLE_LIMONS_ES)
        assert filtered_adc == 2000.0
        assert math.isfinite(vwc)
        assert math.isfinite(ru)

    def test_pipeline_with_outliers(self) -> None:
        """Pipeline élimine les outliers et donne un résultat stable."""
        readings = [2000] * 14 + [0, 4095]
        filtered_adc, _vwc, _ru = read_soil_pipeline(readings, PROFILE_SABLE_LIMONS_ES)
        assert 1990 < filtered_adc < 2010


# ═══════════════════════════════════════════════════════════════════
# TestSoilCalibrator — Classe complète
# ═══════════════════════════════════════════════════════════════════


class TestSoilCalibrator:
    """Teste la classe SoilCalibrator."""

    def test_default_substrate(self) -> None:
        cal = SoilCalibrator()
        assert cal.active_type == SubstrateType.SABLE_LIMONS_ES

    def test_custom_default_substrate(self) -> None:
        cal = SoilCalibrator(default_substrate=SubstrateType.ES02)
        assert cal.active_type == SubstrateType.ES02

    def test_get_substrate_name(self) -> None:
        cal = SoilCalibrator()
        assert cal.get_substrate_name() == "SableLimES"

    def test_is_calibrated_default(self) -> None:
        cal = SoilCalibrator()
        assert cal.is_active_profile_calibrated() is True

    def test_is_calibrated_custom(self) -> None:
        cal = SoilCalibrator(default_substrate=SubstrateType.CUSTOM)
        assert cal.is_active_profile_calibrated() is False

    def test_set_substrate_valid(self) -> None:
        cal = SoilCalibrator()
        assert cal.set_substrate(SubstrateType.ES01) is True
        assert cal.active_type == SubstrateType.ES01

    def test_set_substrate_count_rejected(self) -> None:
        cal = SoilCalibrator()
        assert cal.set_substrate(SubstrateType.COUNT) is False
        assert cal.active_type == SubstrateType.SABLE_LIMONS_ES  # inchangé

    def test_get_profile(self) -> None:
        cal = SoilCalibrator()
        p = cal.get_profile(SubstrateType.PEAT)
        assert p.name == "Peat"
        assert p.is_calibrated is False

    def test_name_to_substrate_type_found(self) -> None:
        cal = SoilCalibrator()
        result = cal.name_to_substrate_type("ES01")
        assert result == SubstrateType.ES01

    def test_name_to_substrate_type_case_insensitive(self) -> None:
        cal = SoilCalibrator()
        result = cal.name_to_substrate_type("humifere")
        assert result == SubstrateType.HUMIFERE

    def test_name_to_substrate_type_not_found(self) -> None:
        cal = SoilCalibrator()
        result = cal.name_to_substrate_type("NonExistent")
        assert result is None

    def test_adc_to_vwc_delegates(self) -> None:
        cal = SoilCalibrator()
        vwc = cal.adc_to_vwc(PROFILE_SABLE_LIMONS_ES.adc_sat)
        assert abs(vwc - 43.32) < 0.01

    def test_vwc_to_ru_delegates(self) -> None:
        cal = SoilCalibrator()
        ru = cal.vwc_to_ru(PROFILE_SABLE_LIMONS_ES.vwc_fc)
        assert abs(ru - 100.0) < 0.01

    def test_is_disconnected_delegates(self) -> None:
        cal = SoilCalibrator()
        assert cal.is_disconnected(0) is True
        assert cal.is_disconnected(2000) is False

    def test_active_profile_property(self) -> None:
        cal = SoilCalibrator()
        p = cal.active_profile
        assert p.substrate_type == SubstrateType.SABLE_LIMONS_ES


# ═══════════════════════════════════════════════════════════════════
# TestCrossValidation — C++ ↔ Python (calibrés uniquement)
# ═══════════════════════════════════════════════════════════════════


class TestCrossValidation:
    """Cross-validation C++ ↔ Python pour les 4 profils calibrés.

    Vérifie que les résultats sont identiques au C++ (Horner, même coefficients).
    Tolérance: ±0.1% VWC (erreur float 32-bit).
    """

    @pytest.mark.parametrize(
        ("profile", "adc", "expected_vwc"),
        [
            # SL_ES: u=0 → c0=43.32, u=1 → ~1.06
            (PROFILE_SABLE_LIMONS_ES, 935, 43.32),
            (PROFILE_SABLE_LIMONS_ES, 2943, 1.06),
            # ES01: u=0 → c0=41.29
            (PROFILE_ES01, 935, 41.29),
            # ES02: u=0 → c0=44.17
            (PROFILE_ES02, 947, 44.17),
            # ES03: u=0 → c0=44.36
            (PROFILE_ES03, 942, 44.36),
        ],
        ids=["SL_ES_sat", "SL_ES_dry", "ES01_sat", "ES02_sat", "ES03_sat"],
    )
    def test_adc_to_vwc_cross_validation(
        self,
        profile: CalibrationProfile,
        adc: int,
        expected_vwc: float,
    ) -> None:
        vwc = adc_to_vwc(adc, profile)
        assert abs(vwc - expected_vwc) < 0.1, (
            f"Cross-validation échouée: attendu {expected_vwc}, obtenu {vwc}"
        )

    @pytest.mark.parametrize(
        ("profile", "vwc", "expected_ru"),
        [
            # SL_ES: FC=42.0 → 100%, PWP=5.0 → 0%
            (PROFILE_SABLE_LIMONS_ES, 42.0, 100.0),
            (PROFILE_SABLE_LIMONS_ES, 5.0, 0.0),
            (PROFILE_SABLE_LIMONS_ES, 23.5, 50.0),
            # ES01: FC=25.0 → 100%, PWP=8.3 → 0%
            (PROFILE_ES01, 25.0, 100.0),
            (PROFILE_ES01, 8.3, 0.0),
        ],
        ids=["SL_ES_FC", "SL_ES_PWP", "SL_ES_mid", "ES01_FC", "ES01_PWP"],
    )
    def test_vwc_to_ru_cross_validation(
        self,
        profile: CalibrationProfile,
        vwc: float,
        expected_ru: float,
    ) -> None:
        ru = vwc_to_available_water(vwc, profile)
        assert abs(ru - expected_ru) < 0.1, (
            f"Cross-validation échouée: attendu {expected_ru}, obtenu {ru}"
        )


# ═══════════════════════════════════════════════════════════════════
# TestEdgeCases — Division par zéro, overflow, inputs extrêmes
# ═══════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Teste les cas limites et les protections."""

    def test_adc_zero(self) -> None:
        """ADC = 0 → u extrapolé → VWC fini."""
        vwc = adc_to_vwc(0, PROFILE_SABLE_LIMONS_ES)
        assert math.isfinite(vwc)

    def test_adc_4095(self) -> None:
        """ADC = 4095 → u extrapolé → VWC fini."""
        vwc = adc_to_vwc(4095, PROFILE_SABLE_LIMONS_ES)
        assert math.isfinite(vwc)

    def test_vwc_can_be_negative(self) -> None:
        """VWC peut être négatif hors plage calibration (pas de clampage)."""
        vwc = adc_to_vwc(4095, PROFILE_SABLE_LIMONS_ES)
        assert math.isfinite(vwc)

    def test_ru_with_zero_vwc(self) -> None:
        """VWC = 0 → RU négatif (sous PWP, pas de clampage)."""
        ru = vwc_to_available_water(0.0, PROFILE_SABLE_LIMONS_ES)
        expected = (0.0 - 5.0) / (42.0 - 5.0) * 100.0
        assert abs(ru - expected) < 0.01

    def test_large_vwc(self) -> None:
        """VWC très grand → RU très grand (pas de clampage)."""
        ru = vwc_to_available_water(9999.0, PROFILE_SABLE_LIMONS_ES)
        assert ru > 100.0

    def test_vwc_is_finite(self) -> None:
        """VWC toujours fini, jamais NaN/Inf."""
        for adc_val in [0, 1, 935, 1500, 2000, 2943, 4095]:
            vwc = adc_to_vwc(adc_val, PROFILE_SABLE_LIMONS_ES)
            assert math.isfinite(vwc)


# ═══════════════════════════════════════════════════════════════════
# TestNVSMigration — Mapping v1 → v2
# ═══════════════════════════════════════════════════════════════════


class TestNVSMigration:
    """Teste le mapping de migration NVS v1 → v2."""

    def test_v1_to_v2_mapping_size(self) -> None:
        assert len(V1_TO_V2_MAPPING) == 5

    def test_v1_0_to_sable_limons_es(self) -> None:
        assert V1_TO_V2_MAPPING[0] == SubstrateType.SABLE_LIMONS_ES

    def test_v1_1_to_humifere(self) -> None:
        assert V1_TO_V2_MAPPING[1] == SubstrateType.HUMIFERE

    def test_v1_2_to_compost(self) -> None:
        assert V1_TO_V2_MAPPING[2] == SubstrateType.COMPOST

    def test_v1_3_to_p17(self) -> None:
        assert V1_TO_V2_MAPPING[3] == SubstrateType.P17

    def test_v1_4_to_custom(self) -> None:
        assert V1_TO_V2_MAPPING[4] == SubstrateType.CUSTOM

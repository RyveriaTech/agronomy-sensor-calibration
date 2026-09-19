# Agronomy Sensor Calibration — Modélisation & Étalonnage Scientifique de Capteurs IoT

> **Auteur :** Développé par Smail Samy  
> **Statut :** Fonctionnel & Éprouvé sur données gravimétriques réelles de terrain  
> **Technologies :** Python 3.10+, NumPy, SciPy, Pydantic v2, Pytest  

---

## 1. Contexte & Démarche Scientifique

Dans l'agriculture de précision et le maraîchage biologique en sol vivant (MSV), la précision des mesures climatiques et édaphiques conditionne directement la santé végétale et le pilotage de l'irrigation.  
Les capteurs électroniques à bas coût (ex: sondes d'humidité capacitives, capteurs de lumière I2C) présentent des comportements non-linéaires et des dérives nécessitant un étalonnage rigoureux.

Ce toolkit regroupe l'ensemble des modèles mathématiques, scripts d'analyse statistique et procédures de calibration développés et validés sur le terrain (Normandie, 2026).

---

## 2. Modèles & Modules Inclus

### 2.1 Calibration Multi-Substrats de Sonde Capacitive de Sol (`soil_calibration.py`)
- **Modélisation :** Polynôme cubique normalisé étalonné à partir de **570 mesures gravimétriques réelles** (38 conditions x 15 répétitions sur 3 emplacements de serres maraîchères).
- **Indicateurs calculés :** Teneur en eau volumique ($VWC$ en %) et Réserve Utile (%RU).
- **Performance statistique :** $R^2$ moyen = 0.9905, $RMSE$ moyen = 1.40 % VWC.
- **Typologie des sols :** 14 types de substrats supportés (sable-limon, terreau horticole, sol argilo-limoneux, etc.) + mode `CUSTOM` paramétrable.
- **Filtrage avancé :** Élimination des valeurs aberrantes par filtre IQR / Sigma clipping et lissage exponentiel.

### 2.2 Étalonnage Non-Linéaire du Capteur Solaire Vishay VEML7700 (`analyze_veml7700.py`)
- **Méthodologie :** Comparaison point à point des lectures du capteur VEML7700 avec un luxmètre de laboratoire étalonné sur site.
- **Analyse de régression :** Benchmark de 5 modèles (linéaire, linéaire contraint à l'origine, polynomial degré 2, cubique, loi de puissance).
- **Détection de saturation :** Identification des non-linéarités en forte illumination (> 15 000 Lux) et application d'une fonction de transfert corrigée.

### 2.3 Calculs Agro-Climatiques Avancés (`climate_metrics.py`)
- **Déficit de Pression de Vapeur (DPV en kPa) :** Calcul de la tension de vapeur saturante selon les formules de Tetens / Goff-Gratch pour anticiper le stress hydrique ou les attaques fongiques (mildiou, botrytis).
- **Point de Rosée (Dew Point en °C) :** Évaluation des risques de condensation foliaire.

---

## 3. Architecture du Projet

```
agronomy-sensor-calibration/
├── src/
│   ├── soil_calibration.py        # Modèle de référence polynomial cubique Pydantic
│   ├── analyze_veml7700.py        # Script d'analyse de régression VEML vs Luxmètre
│   ├── analyze_calibration_data.py # Outil complémentaire d'exploration statistique
│   └── climate_metrics.py         # Fonctions agronomiques (DPV, Point de rosée)
├── tests/
│   └── test_soil_calibration.py   # Suite de tests unitaires Pytest
├── data/
│   └── veml7700_vs_luxmeter.csv   # Dataset réel de calibration (Luxmètre vs VEML7700)
├── requirements.txt               # Dépendances Python (numpy, scipy, pydantic, pytest)
└── NOTICE.md                      # Mentions légales et responsabilité
```

---

## 4. Installation & Utilisation

```bash
# Installation des dépendances
pip install -r requirements.txt

# Lancer la suite de tests unitaires
pytest tests/

# Exécuter l'analyse de régression sur le capteur de lumière
python src/analyze_veml7700.py
```

---

## 5. Auteur & Mention Légale

Développé par Smail Samy

Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation, de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les limites permises par la loi applicable, l’auteur décline toute responsabilité pour les dommages résultant de son utilisation.

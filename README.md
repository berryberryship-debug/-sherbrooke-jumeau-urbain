# Sherbrooke — Jumeau Urbain

**Modélisation diagnostique de la couche limite urbaine à Sherbrooke (Québec) : stratification thermique ($N^2$, $H_{\text{mix}}$) et traceurs ioniques filtrés par la canopée.**

Ce projet rassemble les travaux de simulation numérique menés sous **Axiômes BaseLabs** pour caractériser le couplage entre la géométrie urbaine (topographie, voirie, couvert arboré), la dynamique thermodynamique de l'air et la distribution des ions atmosphériques.

---

## Définition et portée scientifique

Ce dépôt modélise l'air urbain en distinguant clairement ce qui est **moteur** de ce qui est **traceur** :

- **Stratification thermique (moteur physique)** : la dynamique verticale de la couche limite est caractérisée par la fréquence de Brunt–Väisälä ($N^2$) et la hauteur de la couche de mélange ($H_{\text{mix}}$). En régime anticyclonique d'été à vent faible, la stabilité bascule fortement entre la convection diurne et l'inversion nocturne.
- **Ions atmosphériques (traceurs diagnostiques)** : les ions ne sont pas traités comme des forces mécaniques poussant le vent, mais comme des indicateurs de l'état du fluide (charge en aérosols, humidité relative, filtration par la canopée).
- **Modèle à deux populations** : le solveur suit séparément les **ions légers** ($n_{\text{light}}$) et les **ions lourds** ($n_{\text{heavy}}$ issus de l'attachement ion-aérosol). Le rapport $n_{\text{light}}/n_{\text{heavy}}$ et le contraste canopée / rue minéralisée constituent des prédictions directement mesurables.
- **Effet de canopée** : la végétation est modélisée comme un opérateur de filtration des particules fines ($\eta_{\text{can}}$) et de dépôt foliaire ($k_{\text{leaf}}$), avec un terme d'effet couronne strictement conditionnel aux forts champs orageux.

---

## Structure du dépôt

```text
sherbrooke-jumeau-urbain/
├── README.md
├── src/
│   └── jumeau_sherbrooke.py          # Moteur principal unifié (unités SI, N², ions L/H)
├── results/                          # Sorties CSV et figures PNG de référence
│   ├── ehd_engine_results.csv
│   ├── sherbrooke_ehd_advection_results.csv
│   ├── sherbrooke_ehd_master_results.csv
│   ├── sherbrooke_ehd_matrix_results.csv
│   ├── sherbrooke_ehd_trinity_results.csv
│   ├── sherbrooke_orographique_plateau.png
│   ├── sherbrooke_piston_urbain.png
│   └── sherbrooke_telemetrie_complete.png
└── archive/                          # Anciens scripts exploratoires (historique)
    ├── ehd_sherbrooke.py
    ├── sherbrooke_ehd_advection.py
    ├── sherbrooke_ehd_master.py
    ├── sherbrooke_ehd_matrix.py
    ├── sherbrooke_opt.py
    ├── sherbrooke_orographique.py
    ├── sherbrooke_phenomenologique.py
    ├── sherbrooke_piston_urbain.py
    ├── sherbrooke_rdcea_streaming.py
    ├── sherbrooke_rdcea_v4.py
    ├── sherbrooke_telemetrie_complete.py
    └── sherbrooke_thermo_ionique.py

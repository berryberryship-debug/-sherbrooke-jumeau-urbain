# Protocole de validation terrain — Sherbrooke

Ce protocole définit deux campagnes de mesure légères permettant de tester les prédictions du modèle (`src/jumeau_sherbrooke.py`, `src/cycle_diurne_statique.py` et `src/analyse_sensibilite_ions.py`).

---

## 1. Sites ciblés

- **Mont-Bellevue (interface asphalte / forêt)** : contraste marqué entre rue minéralisée exposée et couvert feuillu dense.
- **Gorges de la Magog (couloir encaissé)** : zone favorable au piégeage d'air froid et à l'inversion thermique nocturne.

---

## 2. Campagne A — Stratification verticale ($N^2$ et $H_{\text{mix}}$)

**Objectif :** mesurer l'amplitude diurne de la fréquence de Brunt–Väisälä ($N^2$) entre une journée ordinaire et un régime anticyclonique d'été à vent faible.

**Matériel minimal :**
- 4 capteurs de température (et d'humidité relative à la base) fixés sur un mât ou une structure verticale à **0,5 m, 2 m, 5 m et 10 m**.
- Acquisition continue toutes les **60 secondes** sur **3 jours** (anticyclone d'été, journée ordinaire, nuit claire).

**Prédiction testable :**
- Journée anticyclonique ensoleillée à vent faible : variation de $N^2$ d'au moins un facteur **$10^3$** entre 04 h 00 et 14 h 00.
- Journée ordinaire : variation de l'ordre de **$10^1$ à $10^2$**.

---

## 3. Campagne B — Contraste ionique rue / canopée

**Objectif :** tester le modèle à deux populations ($n_{\text{light}}$ / $n_{\text{heavy}}$) filtrées par la canopée ($\eta_{\text{can}}$).

**Matériel minimal :**
- 2 compteurs d'ions légers de type **Gerdien** (ou 1 compteur déplacé en alternance rapide).
- Points de mesure à **0 m, 5 m et 15 m** dans la rue minéralisée, puis à **0 m, 5 m et 15 m** sous la canopée adjacente (même jour, même plage horaire).

**Prédictions testables :**
1. **Ratio canopée / rue** : $n_{\text{light}}(\text{canopée}) / n_{\text{light}}(\text{rue})$ compris entre **1,4 et 2,5** (selon le taux de filtration locale $\eta_{\text{can}}$).
   - *Critère de réfutation :* ratio mesuré < 1,2 ou > 5.
2. **Effet couronne conditionnel (orage)** : aucune hausse significative d'ions attribuable aux feuilles sous beau temps ($E \approx 100\text{–}150\text{ V/m}$). Des pics brefs (< 10 min) ne doivent apparaître qu'en présence d'un fort champ orageux ($\sim 5\text{ kV/m}$ et plus).

---

## 4. Format des relevés recommandés

Enregistrer les séries brutes au format CSV dans `results/` avec les colonnes :
```text
timestamp_iso,site,zone,hauteur_m,T_c,RH_pct,P_hpa,n_light_cm3,commentaire

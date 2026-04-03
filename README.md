# 🏡 Prédicteur de Gamme de Prix Immobilier (Pipeline MLOps sur Snowflake)

**Évaluation Data Engineering & Machine Learning** **Groupe :** SAMEDY Jeff, GODZO Lima, BRINKMAN Jade


---

## 📑 Sommaire
1. [Aperçu du Projet](#aperçu-du-projet)
2. [Architecture et Technologies](#architecture-et-technologies)
3. [Pipeline de Data Engineering](#pipeline-de-data-engineering)
4. [Machine Learning & MLOps](#machine-learning--mlops)
5. [Application Streamlit](#application-streamlit)
6. [Structure du Dépôt](#structure-du-dépôt)

---

## 🎯 Aperçu du Projet
Ce projet a pour objectif de prédire si une propriété immobilière se situe dans la tranche de prix **Standard** (en dessous de la médiane du marché) ou **Supérieure** (au-dessus de la médiane), en fonction de ses caractéristiques (surface, nombre de chambres, présence de climatisation, etc.). 

L'intégralité du cycle de vie de la donnée, de l'ingestion brute au déploiement de l'interface utilisateur, a été réalisée directement au sein de l'écosystème **Snowflake**.

---

## 🛠️ Architecture et Technologies
* **Stockage Cloud :** Amazon S3 (Datalake externe)
* **Plateforme Data & Compute :** Snowflake
* **Manipulation des données :** Snowpark pour Python, Pandas
* **Machine Learning :** Scikit-learn (Preprocessing), XGBoost (Modélisation)
* **MLOps :** Snowflake Model Registry
* **Interface Utilisateur :** Streamlit (déployé nativement sur Snowflake)

---

## ⚙️ Pipeline de Data Engineering

### 1. Ingestion des données complexes
Le dataset source était stocké sur un bucket S3 sous un format JSON non standardisé. Nous avons mis en place une stratégie d'ingestion robuste :
- Création d'un `STAGE` Snowflake pointant vers S3.
- Lecture via un format de texte brut (contournement des erreurs de parsing direct).
- Reconstruction structurée du DataFrame via Python/Pandas avant l'insertion dans la table cible `HOUSE_PRICES`.

### 2. Nettoyage et Feature Engineering
- **Casting :** Forçage des types numériques sur les variables continues (`AREA`, `BEDROOMS`, etc.).
- **Encodage binaire :** Transformation des colonnes textuelles (ex: "Yes"/"No" pour `AIRCONDITIONING`, `GUESTROOM`) en valeurs numériques (1/0).
- **Label Encoding :** Conversion de la variable `FURNISHINGSTATUS` (Meublé, Semi-meublé, Non meublé) en entiers.
- **Normalisation :** Application d'un `StandardScaler` pour mettre à l'échelle toutes les variables (indispensable pour la stabilité du modèle).

### 3. Création de la variable cible
Pour répondre à un problème de classification binaire, le prix de vente brut (`PRICE`) a été transformé en variable catégorielle (`PRICE_CLASS`) calculée à partir du prix médian du dataset.

---

## 🧠 Machine Learning & MLOps

### Modélisation
L'algorithme retenu est **XGBoost Classifier**.
Pour maximiser les performances, nous avons procédé à une optimisation des hyperparamètres via **Grid Search** avec validation croisée (`cv=3`), explorant différentes combinaisons pour :
* `n_estimators` (50, 100)
* `max_depth` (3, 5)
* `learning_rate` (0.01, 0.1)

### 📊 Performances obtenues sur le jeu de test
* **Accuracy :** [Insérez le score, ex : 0.87]
* **Precision :** [Insérez le score, ex : 0.85]
* **Recall :** [Insérez le score, ex : 0.88]

*Analyse d'importance : La matrice de corrélation globale montre que la surface (`AREA`), le nombre de salles de bain (`BATHROOMS`) et la présence d'une climatisation (`AIRCONDITIONING`) sont les variables les plus corrélées au prix.*

### MLOps (Snowflake Registry)
Le meilleur modèle issu du Grid Search a été poussé dans le **Snowflake Model Registry (version v4)**. 
Une attention particulière a été portée à la **signature du modèle** : nous avons recréé un DataFrame Pandas après la normalisation pour forcer Snowflake à mémoriser les vrais noms des 12 caractéristiques (`input_features`), évitant ainsi les erreurs classiques d'inférence en production.

Les prédictions de test ont été générées depuis le Registry et stockées dans la table `HOUSE_PRICES_PREDICTIONS`.

---

## 🖥️ Application Streamlit
Une application web interactive a été développée et hébergée directement sur le Warehouse Snowflake. Elle permet à un utilisateur final de :
1. Saisir les caractéristiques d'une propriété via des sliders et menus déroulants.
2. Déclencher un pré-traitement à la volée (le même `StandardScaler` que l'entraînement).
3. Interroger le modèle `v4` via le Snowflake Registry.
4. Afficher instantanément l'estimation de la gamme de prix.

---

## 📂 Structure du Dépôt

```text
📁 MBAESG_[VOTRE_PROMO]_[VOTRE_CLASSE]_EVALUATION_DATAENGINEER_MLOPS
├── 📄 notebook_snowflake.py  # Pipeline complet : Ingestion, Préparation, Entraînement, Registry
├── 📄 streamlit_app.py       # Code de l'interface utilisateur Streamlit hébergée
└── 📄 README.md              # Documentation technique et analyse du projet
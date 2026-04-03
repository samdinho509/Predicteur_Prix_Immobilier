# ==========================================
# IMPORTS NÉCESSAIRES
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from xgboost import XGBClassifier
from snowflake.ml.registry import Registry
from snowflake.snowpark.context import get_active_session

# Récupération de la session Snowflake
session = get_active_session()
current_db = session.get_current_database().replace('"', '')
current_schema = session.get_current_schema().replace('"', '')

# ==========================================
# ÉTAPE 1 & 2 : CONFIGURATION ET INGESTION
# ==========================================
print("--- ÉTAPE 1 & 2 : INGESTION ---")
session.sql("CREATE OR REPLACE STAGE house_price_stage URL = 's3://logbrain-datalake/datasets/house_price/'").collect()
session.sql("CREATE OR REPLACE FILE FORMAT format_texte_brut TYPE = CSV FIELD_DELIMITER = NONE").collect()

lignes = session.sql("SELECT $1 FROM @house_price_stage/Housing_Price_Data.json (FILE_FORMAT => 'format_texte_brut')").collect()
contenu_fichier = "\n".join([ligne[0] for ligne in lignes])

# Détection intelligente JSON vs CSV
if contenu_fichier.strip().startswith(('{', '[')):
    df = pd.read_json(io.StringIO(contenu_fichier))
else:
    df = pd.read_csv(io.StringIO(contenu_fichier))

# Nettoyage et sauvegarde dans Snowflake
df.columns = [str(col).upper().replace('"', '').strip() for col in df.columns]
session.create_dataframe(df).write.mode("overwrite").save_as_table("HOUSE_PRICES")
print("✅ Données brutes chargées et sauvegardées dans la table HOUSE_PRICES.")

# ==========================================
# ÉTAPE 4 (avancée) : PRÉPARATION DES DONNÉES
# ==========================================
# On fait la préparation AVANT l'exploration pour avoir la matrice complète !
print("\n--- ÉTAPE 4 : PRÉPARATION ET ENCODAGE ---")

# Sécurité : forcer le format numérique sur les colonnes évidentes
colonnes_attendues = ['PRICE', 'AREA', 'BEDROOMS', 'BATHROOMS', 'STORIES', 'PARKING']
for col in colonnes_attendues:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Encodage des colonnes Oui/Non (Yes/No)
binary_cols = ['MAINROAD', 'GUESTROOM', 'BASEMENT', 'HOTWATERHEATING', 'AIRCONDITIONING', 'PREFAREA']
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

# Encodage de l'ameublement (0, 1, 2)
if 'FURNISHINGSTATUS' in df.columns:
    le = LabelEncoder()
    df['FURNISHINGSTATUS'] = le.fit_transform(df['FURNISHINGSTATUS'].astype(str))

# Création de la cible (Classification Binaire)
median_price = df['PRICE'].median()
df['PRICE_CLASS'] = (df['PRICE'] > median_price).astype(int)
print("✅ Données transformées en valeurs 100% numériques.")

# ==========================================
# ÉTAPE 3 : EXPLORATION (MATRICE COMPLÈTE)
# ==========================================
print("\n--- ÉTAPE 3 : EXPLORATION ---")
plt.figure(figsize=(14, 12))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Matrice de Corrélation Globale (Toutes les caractéristiques)", fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ==========================================
# SUITE DE L'ÉTAPE 4 : SCALING ET SPLIT
# ==========================================
X = df.drop(['PRICE', 'PRICE_CLASS'], axis=1) # On retire le prix brut et la cible
y = df['PRICE_CLASS']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# On recrée un DataFrame pour conserver la "signature" (noms des colonnes)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=0.2, random_state=42)
print("✅ Données normalisées et séparées en Train / Test.")

# ==========================================
# ÉTAPE 5, 6 & 7 : ENTRAÎNEMENT ET OPTIMISATION
# ==========================================
print("\n--- ÉTAPE 5 à 7 : ENTRAÎNEMENT ET OPTIMISATION (Grid Search) ---")
param_grid = {'n_estimators': [50, 100], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}

grid_search = GridSearchCV(estimator=XGBClassifier(random_state=42, eval_metric='logloss'), 
                           param_grid=param_grid, scoring='accuracy', cv=3)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred_opt = best_model.predict(X_test)

opt_accuracy = accuracy_score(y_test, y_pred_opt)
opt_precision = precision_score(y_test, y_pred_opt)
opt_recall = recall_score(y_test, y_pred_opt)

print(f"Meilleurs paramètres : {grid_search.best_params_}")
print(f"Accuracy optimisée  : {opt_accuracy:.4f}")
print(f"Precision optimisée : {opt_precision:.4f}")
print(f"Recall optimisé     : {opt_recall:.4f}")

# ==========================================
# ÉTAPE 8 : STOCKAGE DANS LE MODEL REGISTRY
# ==========================================
print("\n--- ÉTAPE 8 : REGISTRY ---")
reg = Registry(session=session, database_name=current_db, schema_name=current_schema)
model_name = "house_price_classifier"

try:
    mv = reg.log_model(
        model=best_model,
        model_name=model_name,
        version_name="v4", # On utilise la v4 pour être tranquille
        sample_input_data=X_train[:5], # Préserve la signature des colonnes
        metrics={"Accuracy": opt_accuracy, "Precision": opt_precision, "Recall": opt_recall},
        target_platforms=["WAREHOUSE"] # Autorise l'inférence dans Snowflake
    )
    print(f"✅ Modèle '{model_name}' version v4 enregistré !")
except Exception as e:
    print(f"⚠️ Info Registry : {e}")

# ==========================================
# ÉTAPE 9 : INFÉRENCE SUR NOUVELLES DONNÉES
# ==========================================
print("\n--- ÉTAPE 9 : INFÉRENCE ---")
model_ref = reg.get_model(model_name).version("v4")

# On prend 5 lignes du set de test pour simuler de nouvelles prédictions
nouvelles_donnees_df = X_test[:5].copy() 
snowpark_nouvelles_donnees = session.create_dataframe(nouvelles_donnees_df)

resultats_inference = model_ref.run(snowpark_nouvelles_donnees, function_name="predict")
resultats_inference.write.mode("overwrite").save_as_table("HOUSE_PRICES_PREDICTIONS")

print("✅ Inférence terminée, résultats sauvegardés dans la table HOUSE_PRICES_PREDICTIONS.")
display(resultats_inference.to_pandas())
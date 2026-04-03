import streamlit as st
import pandas as pd
import numpy as np
from snowflake.snowpark.context import get_active_session
from snowflake.ml.registry import Registry
from sklearn.preprocessing import StandardScaler

# Configuration de la page
st.set_page_config(page_title="House Price Predictor", layout="wide")

st.title("🏡 Prédicteur de Gamme de Prix Immobilier")
st.write("Cette application utilise un modèle XGBoost entraîné sur Snowflake pour prédire si une maison se situe dans la tranche haute du marché.")

# --- INITIALISATION SNOWFLAKE ---
session = get_active_session()
current_db = session.get_current_database().replace('"', '')
current_schema = session.get_current_schema().replace('"', '')
reg = Registry(session=session, database_name=current_db, schema_name=current_schema)

# --- FONCTION POUR RECRÉER LE SCALER (Normalisation) ---
@st.cache_data
def get_trained_scaler():
    # On récupère les données de la table pour ré-entraîner le scaler sur les mêmes bases
    df_raw = session.table("HOUSE_PRICES").to_pandas()
    
    # Prétraitement identique au Notebook
    binary_cols = ['MAINROAD', 'GUESTROOM', 'BASEMENT', 'HOTWATERHEATING', 'AIRCONDITIONING', 'PREFAREA']
    for col in binary_cols:
        if col in df_raw.columns:
            df_raw[col] = df_raw[col].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    
    furnishing_map = {"furnished": 0, "semi-furnished": 1, "unfurnished": 2}
    if 'FURNISHINGSTATUS' in df_raw.columns:
        df_raw['FURNISHINGSTATUS'] = df_raw['FURNISHINGSTATUS'].astype(str).str.lower().map(furnishing_map)
    
    # On retire les colonnes de prix pour le fit
    X_train_to_fit = df_raw.drop(['PRICE'], axis=1)
    if 'PRICE_CLASS' in X_train_to_fit.columns:
        X_train_to_fit = X_train_to_fit.drop(['PRICE_CLASS'], axis=1)
        
    scaler = StandardScaler()
    scaler.fit(X_train_to_fit)
    return scaler, X_train_to_fit.columns.tolist()

scaler, feature_columns = get_trained_scaler()

# --- INTERFACE SAISIE UTILISATEUR ---
st.subheader("Caractères de la propriété")
col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("Surface totale (m²)", min_value=10, value=150)
    bedrooms = st.slider("Nombre de chambres", 1, 10, 3)
    bathrooms = st.slider("Nombre de salles de bain", 1, 5, 2)
    stories = st.slider("Nombre d'étages", 1, 4, 1)

with col2:
    parking = st.slider("Places de parking", 0, 5, 1)
    mainroad = 1 if st.selectbox("Accès route principale ?", ["Oui", "Non"]) == "Oui" else 0
    guestroom = 1 if st.selectbox("Chambre d'amis ?", ["Oui", "Non"]) == "Oui" else 0
    basement = 1 if st.selectbox("Sous-sol ?", ["Oui", "Non"]) == "Oui" else 0

with col3:
    hotwater = 1 if st.selectbox("Chauffage eau chaude ?", ["Oui", "Non"]) == "Oui" else 0
    aircond = 1 if st.selectbox("Climatisation ?", ["Oui", "Non"]) == "Oui" else 0
    prefarea = 1 if st.selectbox("Zone privilégiée ?", ["Oui", "Non"]) == "Oui" else 0
    furnishing_dict = {"Meublé": 0, "Semi-meublé": 1, "Non meublé": 2}
    furnishing = furnishing_dict[st.selectbox("État d'ameublement", list(furnishing_dict.keys()))]

# --- BOUTON DE PRÉDICTION ---
st.divider()
if st.button("🔍 Estimer la gamme de prix"):
    # Construction du vecteur de données (ordre strict des colonnes)
    input_data = [[
        area, bedrooms, bathrooms, stories, mainroad, guestroom, 
        basement, hotwater, aircond, parking, prefarea, furnishing
    ]]
    
    df_input = pd.DataFrame(input_data, columns=feature_columns)
    
    try:
        # 1. Normalisation (Scaling)
        df_input_scaled = scaler.transform(df_input)
        df_input_final = pd.DataFrame(df_input_scaled, columns=feature_columns)
        
        # 2. Appel du modèle v4 dans le Registry
        model = reg.get_model("house_price_classifier").version("v4")
        snowpark_df = session.create_dataframe(df_input_final)
        
        # 3. Inférence
        result = model.run(snowpark_df, function_name="predict")
        prediction = result.to_pandas().iloc[0, -1]
        
        # 4. Affichage du résultat
        st.subheader("Résultat de l'analyse :")
        if prediction == 1:
            st.success("💎 **Gamme de prix : SUPÉRIEURE** (Prix estimé au-dessus de la médiane du secteur)")
            st.metric("Classe prédite", "Haut de gamme")
        else:
            st.info("📊 **Gamme de prix : STANDARD** (Prix estimé en-dessous de la médiane du secteur)")
            st.metric("Classe prédite", "Standard")
            
    except Exception as e:
        st.error(f"Une erreur est survenue lors de l'inférence : {e}")

st.sidebar.info(f"Modèle actif : house_price_classifier (v4)")
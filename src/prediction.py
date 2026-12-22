from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from sqlalchemy import text
from src.database import engine

# ==========================================
# 1. LOAD MODEL DAN SHAP CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.pkl"
SHAP_PATH = BASE_DIR / "models" / "shap_config.pkl"

churn_pipeline = joblib.load(MODEL_PATH)
shap_config = joblib.load(SHAP_PATH)

X_background = shap_config["background"]
feature_names = shap_config["feature_names"]

best_model = churn_pipeline.named_steps["classifier"]

explainer = shap.Explainer(best_model, X_background, feature_names=feature_names)


# ==========================================
# 2. HELPER: MENENTUKAN LEVEL RISIKO
# ==========================================


def get_risk_level(probability):

    if probability >= 0.60:
        return "High"
    elif probability >= 0.30:
        return "Medium"
    else:
        return "Low"


# ==========================================
# 3. HELPER: MEMBERSIHKAN NAMA FITUR
# ==========================================


def clean_feature_name(feature):

    return feature.replace("num__", "").replace("cat__", "").replace("_", " ")


# ==========================================
# 4. PREDIKSI SATU PELANGGAN
# ==========================================


def predict_churn(customer_id):

    query = text("""
        SELECT *
        FROM customers
        WHERE "customerID" = :customer_id
    """)

    customer = pd.read_sql(query, engine, params={"customer_id": customer_id})

    if customer.empty:
        raise ValueError(f"Pelanggan dengan ID {customer_id} tidak ditemukan.")

    # Hapus kolom identitas dan target
    X_customer = customer.drop(columns=["customerID", "Churn"])

    # Prediksi probabilitas churn
    probability = float(churn_pipeline.predict_proba(X_customer)[0, 1])

    risk_level = get_risk_level(probability)

    # Transformasi data menggunakan preprocessor
    X_processed = churn_pipeline.named_steps["preprocessor"].transform(X_customer)

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    # Menghitung kontribusi SHAP
    shap_result = explainer(X_processed)

    shap_values = np.asarray(shap_result.values)

    # Mengambil kontribusi kelas churn jika output 3 dimensi
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    customer_shap = shap_values[0]

    # Mengurutkan 5 faktor dengan pengaruh terbesar
    top_indices = np.argsort(np.abs(customer_shap))[::-1][:5]

    top_factors = []

    for index in top_indices:

        value = float(customer_shap[index])

        top_factors.append(
            {
                "feature": clean_feature_name(feature_names[index]),
                "shap_value": value,
                "impact": (
                    "Meningkatkan risiko churn"
                    if value > 0
                    else "Menurunkan risiko churn"
                ),
            }
        )

    return {
        "customer_id": customer_id,
        "churn_probability": probability,
        "risk_level": risk_level,
        "top_factors": top_factors,
    }


# ==========================================
# 5. DAFTAR PRIORITAS PELANGGAN
# ==========================================


def daftar_prioritas(top_n=None):

    query = text("SELECT * FROM customers")

    customers = pd.read_sql(query, engine)

    if customers.empty:
        return pd.DataFrame()

    # Simpan ID pelanggan
    customer_ids = customers["customerID"].copy()

    # Hapus ID dan target dari fitur model
    X_customers = customers.drop(columns=["customerID", "Churn"])

    # Prediksi seluruh pelanggan
    probabilities = churn_pipeline.predict_proba(X_customers)[:, 1]

    result = pd.DataFrame(
        {"customerID": customer_ids, "churn_probability": probabilities}
    )

    result["risk_level"] = result["churn_probability"].apply(get_risk_level)

    # Urutkan dari risiko tertinggi
    result = result.sort_values(by="churn_probability", ascending=False).reset_index(
        drop=True
    )

    if top_n is not None:
        result = result.head(top_n)

    return result

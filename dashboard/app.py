import streamlit as st 
import pandas as pd 
import numpy as np 
import pickle
import re
import os
import matplotlib.pyplot as plt 

st.set_page_config(page_title="Churn & Sentiment Engine", layout="wide", page_icon="")

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')

@st.cache_resource
def load_artifacts():
    artifacts = {}
    with open(f'{MODEL_DIR}/sentiment_tfidf_vectorizer.pkl', 'rb') as f:
        artifacts['tfidf'] = pickle.load(f)
    with open(f'{MODEL_DIR}/sentiment_classifier.pkl', 'rb') as f:
        artifacts['sentiment_clf'] = pickle.load(f)
    with open(f'{MODEL_DIR}/scaler.pkl', 'rb') as f:
        artifacts['scaler'] = pickle.load(f)
    with open(f'{MODEL_DIR}/pca.pkl', 'rb') as f:
        artifacts['pca'] = pickle.load(f)
    with open(f'{MODEL_DIR}/kmeans.pkl', 'rb') as f:
        artifacts['kmeans'] = pickle.load(f)
    with open(f'{MODEL_DIR}/cluster_feature_columns.pkl', 'rb') as f:
        artifacts['cluster_feature_columns'] = pickle.load(f)
    with open(f'{MODEL_DIR}/cluster_to_persona.pkl', 'rb') as f:
        artifacts['cluster_to_persona'] = pickle.load(f)
    with open(f'{MODEL_DIR}/final_churn_model.pkl', 'rb') as f:
        artifacts['churn_model'] = pickle.load(f)
    with open(f'{MODEL_DIR}/final_feature_columns.pkl', 'rb') as f:
        artifacts['final_feature_columns'] = pickle.load(f)
    return artifacts

@st.cache_data
def load_customer_data():
    return pd.read_csv(f'{DATA_DIR}/churn_final_scored.csv')

artifacts = load_artifacts()
customers_df = load_customer_data()

NUMERIC_FEATURES = [
    'Tenure', 'CityTier', 'WarehouseToHome', 'HourSpendOnApp',
    'NumberOfDeviceRegistered', 'SatisfactionScore', 'NumberOfAddress',
    'Complain', 'OrderAmountHikeFromlastYear', 'CouponUsed', 'OrderCount',
    'DaySinceLastOrder', 'CashbackAmount'
]
CATEGORICAL_FEATURES = [
    'PreferredLoginDevice', 'PreferredPaymentMode', 'Gender',
    'PreferedOrderCat', 'MaritalStatus'
]

def preprocess_text(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t)>2]
    return ' '.join(tokens)

def predict_sentiment_score(raw_text):
    clean = preprocess_text(raw_text)
    vec = artifacts['tfidf'].transform([clean])
    probs = artifacts['sentiment_clf'].predict_proba(vec)
    classes = artifacts['sentiment_clf'].classes_
    probs_df = pd.DataFrame(probs, columns=classes)[[1, 2, 3, 4, 5]]
    return (probs_df.values @ np.array([1, 2, 3, 4, 5])).item()

def estimate_sentiment_from_satisfaction(satisfaction_score, complain):
    target = satisfaction_score - (1.5 if complain else 0)
    return float(np.clip(target, 1, 5))

def assign_persona(row_dict):
    single = pd.DataFrame([row_dict])
    X_num = single[NUMERIC_FEATURES]
    X_cat = pd.get_dummies(single[CATEGORICAL_FEATURES])
    X_cluster = pd.concat([X_num, X_cat], axis=1)
    X_cluster = X_cluster.reindex(columns=artifacts['cluster_feature_columns'], fill_value=0)
 
    X_scaled = artifacts['scaler'].transform(X_cluster)
    X_pca = artifacts['pca'].transform(X_scaled)
    cluster = artifacts['kmeans'].predict(X_pca)[0]
    return artifacts['cluster_to_persona'].get(cluster, "Unknown"), cluster

def score_churn_risk(row_dict, sentiment_score, persona_name):
    row_dict = dict(row_dict)
    row_dict['sentiment_score'] = sentiment_score
 
    missingness_flags = [c for c in artifacts['final_feature_columns'] if c.endswith('_was_missing')]
    for c in missingness_flags:
        row_dict[c] = 0  
 
    single = pd.DataFrame([row_dict])
    single['persona'] = persona_name
 
    X_num = single[NUMERIC_FEATURES + ['sentiment_score'] + missingness_flags]
    X_cat = pd.get_dummies(single[CATEGORICAL_FEATURES + ['persona']])
    X = pd.concat([X_num, X_cat], axis=1)
    X = X.reindex(columns=artifacts['final_feature_columns'], fill_value=0)
 
    proba = artifacts['churn_model'].predict_proba(X)[0, 1]
    return proba, X

def risk_band(p):
    if p >= 0.6:
        return "🔴 High Risk", "red"
    elif p >= 0.3:
        return "🟡 Medium Risk", "orange"
    else:
        return "🟢 Low Risk", "green"




st.title("Real-Time E-Commerce Customer Churn & Sentiment Engine")
st.caption("Blends behavioral data, unsupervised personas, and NLP sentiment into a single churn risk score.")
 
tab1, tab2, tab3 = st.tabs(["Score a Customer", "Customer Portfolio", "Model Insights"])
 

with tab1:
    st.subheader("Real-Time Risk Scoring")
    st.write("Enter customer behavioral data and (optionally) a recent review to get a live churn risk score.")
 
    col1, col2, col3 = st.columns(3)
    with col1:
        tenure = st.slider("Tenure (months)", 0, 60, 12)
        warehouse_to_home = st.slider("Distance from Warehouse (km)", 0, 130, 15)
        hour_spend = st.slider("Hours Spent on App", 0.0, 5.0, 3.0, 0.1)
        num_devices = st.slider("Number of Devices Registered", 1, 6, 3)
        city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)
 
    with col2:
        satisfaction = st.slider("Satisfaction Score (1-5)", 1, 5, 3)
        num_address = st.slider("Number of Addresses", 1, 10, 2)
        complain = st.selectbox("Filed a Complaint Recently?", ["No", "Yes"]) == "Yes"
        order_hike = st.slider("Order Amount Hike vs Last Year (%)", 0, 30, 15)
        coupon_used = st.slider("Coupons Used", 0, 10, 1)
 
    with col3:
        order_count = st.slider("Order Count", 0, 20, 3)
        days_since_last = st.slider("Days Since Last Order", 0, 60, 5)
        cashback = st.slider("Cashback Amount", 0, 350, 150)
        login_device = st.selectbox("Preferred Login Device", ["Mobile Phone", "Computer"])
        payment_mode = st.selectbox("Preferred Payment Mode",
                                     ["Debit Card", "Credit Card", "E wallet", "Cash on Delivery", "UPI"])
 
    col4, col5 = st.columns(2)
    with col4:
        gender = st.selectbox("Gender", ["Male", "Female"])
        order_cat = st.selectbox("Preferred Order Category",
                                  ["Mobile Phone", "Laptop & Accessory", "Fashion", "Grocery", "Others"])
    with col5:
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
 
    st.markdown("**Optional: paste a recent customer review** for live NLP sentiment scoring")
    review_text = st.text_area("Review text", placeholder="e.g. Delivery was late and the product quality was disappointing...")
 
    if st.button("Score This Customer", type="primary"):
        row_dict = {
            'Tenure': tenure, 'CityTier': city_tier, 'WarehouseToHome': warehouse_to_home,
            'HourSpendOnApp': hour_spend, 'NumberOfDeviceRegistered': num_devices,
            'SatisfactionScore': satisfaction, 'NumberOfAddress': num_address,
            'Complain': int(complain), 'OrderAmountHikeFromlastYear': order_hike,
            'CouponUsed': coupon_used, 'OrderCount': order_count,
            'DaySinceLastOrder': days_since_last, 'CashbackAmount': cashback,
            'PreferredLoginDevice': login_device, 'PreferredPaymentMode': payment_mode,
            'Gender': gender, 'PreferedOrderCat': order_cat, 'MaritalStatus': marital_status
        }
 
        if review_text.strip():
            sentiment_score = predict_sentiment_score(review_text)
            sentiment_source = "live NLP model (from review text)"
        else:
            sentiment_score = estimate_sentiment_from_satisfaction(satisfaction, complain)
            sentiment_source = "estimated from Satisfaction Score (no review text given)"
 
        persona_name, cluster_id = assign_persona(row_dict)
        risk_proba, _ = score_churn_risk(row_dict, sentiment_score, persona_name)
        band_label, band_color = risk_band(risk_proba)
 
        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn Risk Score", f"{risk_proba*100:.1f}%")
        r2.metric("Risk Band", band_label)
        r3.metric("Persona", persona_name)
 
        st.progress(min(max(risk_proba, 0.0), 1.0))
        st.caption(f"Sentiment score: {sentiment_score:.2f} / 5  ·  source: {sentiment_source}")
 
        if risk_proba >= 0.6:
            st.error("This customer is at high risk of churning. Consider proactive outreach (discount, support check-in).")
        elif risk_proba >= 0.3:
            st.warning("This customer shows moderate churn risk. Monitor engagement over the next few orders.")
        else:
            st.success("This customer appears healthy and unlikely to churn soon.")
 

with tab2:
    st.subheader("Customer Portfolio Overview")
 
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", len(customers_df))
    col2.metric("Actual Churn Rate", f"{customers_df['Churn'].mean()*100:.1f}%")
    col3.metric("Avg Predicted Risk", f"{customers_df['churn_risk_score'].mean()*100:.1f}%")
 
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        persona_filter = st.multiselect("Filter by Persona", customers_df['persona'].unique().tolist(),
                                         default=customers_df['persona'].unique().tolist())
    with fcol2:
        risk_threshold = st.slider("Minimum Risk Score to Show", 0.0, 1.0, 0.0, 0.05)
 
    filtered = customers_df[
        (customers_df['persona'].isin(persona_filter)) &
        (customers_df['churn_risk_score'] >= risk_threshold)
    ]
    st.write(f"Showing {len(filtered)} of {len(customers_df)} customers")
 
    display_cols = ['CustomerID', 'persona', 'churn_risk_score', 'Churn', 'Tenure',
                     'SatisfactionScore', 'Complain', 'OrderCount', 'CashbackAmount', 'sentiment_score']
    st.dataframe(
        filtered[display_cols].sort_values('churn_risk_score', ascending=False).head(200),
        use_container_width=True
    )
 
    vcol1, vcol2 = st.columns(2)
    with vcol1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(customers_df['churn_risk_score'], bins=30, color='steelblue')
        ax.set_xlabel("Predicted Churn Risk Score"); ax.set_ylabel("Count")
        ax.set_title("Risk Score Distribution")
        st.pyplot(fig)
    with vcol2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        customers_df.groupby('persona')['churn_risk_score'].mean().sort_values().plot(kind='barh', ax=ax, color='coral')
        ax.set_xlabel("Avg Predicted Risk"); ax.set_title("Average Risk by Persona")
        st.pyplot(fig)
 
 
with tab3:
    st.subheader("Model Insights")
    st.write("Static diagnostics generated during model training.")
 
    img_cols = st.columns(2)
    images = [
        ("Confusion Matrix — Sentiment Model", "confusion_matrix_tfidf.png"),
        ("ROC Curve Comparison", "roc_comparison.png"),
        ("Feature Importance (XGBoost)", "feature_importance.png"),
        ("Final Model Confusion Matrix", "final_confusion_matrix.png"),
        ("Churn Rate by Persona Cluster", "churn_rate_by_cluster.png"),
        ("t-SNE Cluster Visualization", "tsne_clusters.png"),
    ]
    for i, (caption, filename) in enumerate(images):
        path = f'{MODEL_DIR}/{filename}'
        if os.path.exists(path):
            img_cols[i % 2].image(path, caption=caption, use_container_width=True)
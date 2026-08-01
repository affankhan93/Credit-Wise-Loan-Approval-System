# CreditWise-Loan Approval System UI 

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from auth import login_page

# Page configuration 
st.set_page_config(
    page_title="CreditWise Loan Approval",
    page_icon='💳',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Block acces untile user is authenticated
if not login_page():
    st.stop() 


# Styling with CSS in streamlit 
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    footer {visibility: hidden;}
    [data-testid="stAppDeployButton"] {display: none;}
    [data-testid="stMainMenu"] {display: none;}
    header[data-testid="stHeader"] {
        background: transparent;
    }
    /* Keep the sidebar expand button visible and styled to match the theme */
    [data-testid="stExpandSidebarButton"] {
        visibility: visible !important;
    }
    [data-testid="stExpandSidebarButton"] span {
        color: #e7ebff !important;
    }

    .stApp {
        background: radial-gradient(circle at 10% 0%, #131a2b 0%, #0b0f1a 45%, #0b0f1a 100%);
    }

    section[data-testid="stSidebar"] {
        background: #0f1526;
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    .cw-hero {
        padding: 2rem 2.2rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #1b2a4a 0%, #0f1730 100%);
        border: 1px solid rgba(120,150,255,0.18);
        margin-bottom: 1.6rem;
    }
    .cw-hero h1 {
        color: #f4f6ff;
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .cw-hero p {
        color: #9aa5c7;
        font-size: 1.02rem;
        margin: 0;
    }
    .cw-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        background: rgba(99,140,255,0.14);
        color: #7fa2ff;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 0.9rem;
    }

    .cw-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 18px;
        padding: 1.5rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .cw-card h3 {
        color: #e7ebff;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Force light text everywhere — without this, native Streamlit text
       (labels, sidebar text, captions) defaults to dark grey and becomes
       nearly invisible against our dark background. */
    h1, h2, h3, h4, h5, h6, p, span, label, li,
    .stMarkdown, .stCaptionContainer, .stText,
    section[data-testid="stSidebar"] * {
        color: #e7ebff;
    }
    section[data-testid="stSidebar"] .cw-badge,
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #9aa5c7 !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 0.9rem 0.6rem;
        overflow: visible;
    }
    div[data-testid="stMetricLabel"] { color: #9aa5c7 !important; }
    div[data-testid="stMetricValue"] {
        color: #f4f6ff !important;
        font-size: 1.5rem !important;
        white-space: normal !important;
        overflow: visible !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #4f6df5, #7c4fed);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.4rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        box-shadow: 0 8px 24px rgba(79,109,245,0.35);
        transition: transform 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 28px rgba(79,109,245,0.5);
    }

    .cw-result-approved {
        background: linear-gradient(135deg, rgba(34,197,94,0.16), rgba(34,197,94,0.04));
        border: 1px solid rgba(34,197,94,0.4);
        border-radius: 18px;
        padding: 1.8rem;
        text-align: center;
    }
    .cw-result-rejected {
        background: linear-gradient(135deg, rgba(239,68,68,0.16), rgba(239,68,68,0.04));
        border: 1px solid rgba(239,68,68,0.4);
        border-radius: 18px;
        padding: 1.8rem;
        text-align: center;
    }
    .cw-result-title {
        font-size: 1.6rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .cw-result-approved .cw-result-title { color: #4ade80; }
    .cw-result-rejected .cw-result-title { color: #f87171; }
    .cw-result-sub { color: #b9c2e0; font-size: 0.95rem; }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        color: #9aa5c7;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(79,109,245,0.18) !important;
        color: #cdd7ff !important;
    }
</style>
""", unsafe_allow_html=True)

# Load model artifacts 
@st.cache_resource
def load_artifacts():
    return joblib.load('model_artifacts.pkl')


artifacts = load_artifacts()
scaler = artifacts['scaler']
target_encoder = artifacts['le']
onehot_cols = artifacts['onehot_cols']
onehot_encoder = artifacts['onehot_encoder']
raw_categories = artifacts['raw_categories']
feature_columns = artifacts['feature_columns']
numeric_ranges = artifacts['numeric_ranges']
model = artifacts['model']
metrics = artifacts['metrics']

def nr(cols): # numerica column's (min, max, median)
    d = numeric_ranges[cols]
    return d['min'], d['max'], d['median'] 


# Sidebar 
with st.sidebar:
    st.markdown("### 💳 Credit Wise")
    st.caption("Intelligent Loan Approval Engine")
    st.divider()
    st.markdown("**Model in use**")
    st.write("Decision Tree (Classifier)")
    st.divider()
    st.markdown("**Held-out test performance**")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c3, c4 = st.columns(2)
    c3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    c4.metric("F1 Score", f"{metrics['f1_score']*100:.1f}%")
    st.divider()


# Hero header 
st.markdown(""" 
<div class='cw-hero'>
    <div class = 'cw-badge'> XYZ Bank </div>
    <h1> CreditWise Loan Approval System</h1>
    <p> Fill in the applicant's details below to get an instant, data-driven Approve / Reject recommendation.</p>
</div>
""", unsafe_allow_html=True)


# Input Form - organized in tabs
tab1, tab2, tab3 = st.tabs(["👤 Applicant", "💰 Financials", "🏠 Loan Details"])

with tab1:
    st.markdown('<div class="cw-card"><h3> Personal Information </h3>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", raw_categories["Gender"])
        age_min, age_max, age_med = nr("Age")
        age = st.slider("Age", int(age_min), int(age_max), int(age_med))

    with col2:
        marital_status = st.selectbox("Marital Status", raw_categories['Marital_Status'])
        dep_min, dep_max, dep_med = nr("Dependents")
        dependents = st.slider("Dependents", int(dep_min), int(dep_max), int(dep_med))

    with col3:
        education_level = st.selectbox("Education Level", raw_categories['Education_Level'])
        employment_status = st.selectbox("Employment Status", raw_categories['Employment_Status'])
    employer_category = st.selectbox("Employer Category", raw_categories['Employer_Category'])
    st.markdown('</div>', unsafe_allow_html=True)


with tab2:
    st.markdown('<div class="cw-card"<h3> Income & Credit Profile</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        ai_min, ai_max, ai_med = nr("Applicant_Income")
        applicant_income = st.number_input(
            "Applicant Montly Income (₹)", min_value=0.0, max_value=float(ai_max * 10),
            value=float(ai_med), step=1000.00,
            help=f"The Model was trained on income roughly around ₹{ai_min:.0f} - ₹{ai_max:.0f}. Values for outside that range are accepted but prediction may be less reliable."
        )

        cs_min, cs_max, cs_med = nr("Credit_Score")
        credit_score = st.slider("Credit Score", int(cs_min), int(cs_max), int(cs_med))

        s_min, s_max, s_med = nr("Savings")
        savings = st.number_input(
            "Saving (₹)", min_value=0.0, max_value=float(s_max * 10),
            value=float(s_med), step=1000.00
        )

    with col2:
        ci_min, ci_max, ci_med = nr("Coapplicant_Income")
        coapplicant_income = st.number_input(
            "Co-applicant Montly Income (₹)", min_value=0.0, max_value=float(cs_max * 10),
            value=float(ci_med), step=500.00
        )

        el_min, el_max, el_med = nr("Existing_Loans")
        existing_loans = st.slider("Existing Loans", int(el_min), int(el_max), int(el_med))

        dti_min, dti_max, dti_med = nr("DTI_Ratio")
        dti_ratio = st.slider("Debt-to-Income Ratio", float(dti_min), float(dti_max), float(dti_med), step = 0.01)
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="cw-card"><h3> Loan & Property Details</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        loan_purpose = st.selectbox("Loan Prupose", raw_categories["Loan_Purpose"])
        property_area = st.selectbox("Property Area", raw_categories['Property_Area'])

        la_min, la_max, la_med = nr("Loan_Amount")
        loan_amount = st.number_input(
            "Loan Amount (₹)", min_value=float(la_min), max_value=float(la_max * 30),
            value=float(la_med), step=1000.00,
            help=f"The Model was trained on loan amounts roughly ₹{la_min:.0f}-₹{la_max:.0f}. Values far outside the range are accpted but predictions may be less reliable." 
        )

    with col2:
        loan_term_options = [6, 12, 24, 36, 48, 72, 84]
        loan_term = st.select_slider("Loan Term (months)", options=loan_term_options, value=36)
        cv_min, cv_max, cv_med = nr("Collateral_Value")
        collateral_value = st.number_input(
            "Collateral Value (₹)", min_value=0.0, max_value=float(cv_max * 10),
            value=float(cv_med), step=1000.00
        )
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")
predict_clicked = st.button("Evaluate Loan Application", width='stretch')


# Prediction 
def build_input_row():
    row = {
        "Applicant_Income":applicant_income,
        "Coapplicant_Income":coapplicant_income,
        "Age" : age,
        "Dependents":dependents,
        "Credit_Score":credit_score,
        "Existing_Loans":existing_loans,
        "DTI_Ratio":dti_ratio,
        "Savings":savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount" : loan_amount,
        "Loan_Term":loan_term,
        "Marital_Status":marital_status,
        "Loan_Purpose":loan_purpose,
        "Property_Area":property_area,
        "Education_Level":education_level,
        "Gender":gender,
        "Employer_Category":employer_category,
        "Employment_Status":employment_status
    }
    return pd.DataFrame([row])

def preprocess_and_predict(df):
    # One-hot-Encoding
    encoded = onehot_encoder.transform(df[onehot_cols])
    encoded_df = pd.DataFrame(
        encoded, columns=onehot_encoder.get_feature_names_out(onehot_cols), index=df.index
    )
    df = pd.concat([df.drop(columns=onehot_cols), encoded_df], axis=1)

    # Featuer Engineering 
    df['Total_Income'] = df['Applicant_Income'] + df["Coapplicant_Income"]
    df['Monthly_Installment'] = df['Loan_Amount'] / df["Loan_Term"].replace(0,1)
    df['Collateral_Loan_Ratio'] = df['Collateral_Value'] / df['Loan_Amount'].replace(0,1)

    # Align column order exactly to training-time feature order
    df = df.reindex(columns=feature_columns, fill_value=0)

    # Scaling 
    scaled = scaler.transform(df)
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]
    return pred, proba 

if predict_clicked:
    input_df = build_input_row()
    pred, proba = preprocess_and_predict(input_df)
    label = target_encoder.inverse_transform([pred])[0]
    approve_idx = list(target_encoder.classes_).index("Yes")
    approve_prob = proba[approve_idx]

    st.write("")
    result_col, detail_col = st.columns([1, 1.3])

    with result_col:
        if label == "Yes":
            st.markdown(f""" 
            <div class = "cw-result-approved">
                <div style="font-size:2.6rem;">✅</div>
                <div class='cw-result-title'>Loan Approved</div>
                <div class='cw-result-sub'>Model confidence: {approve_prob*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f""" 
            <div class="cw-result-rejected">
                <div style='font-size:2.6rem;'>❌</div>
                <div class='cw-result-title'>Loan Rejected</div>
                <div class='cw-result-sub'> Model confidence: {(1-approve_prob)*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

    with detail_col:
        st.markdown('<div class="cw-card"><h3>Approval Probability</h3>', unsafe_allow_html=True)
        st.progress(float(approve_prob))
        st.caption(f"{approve_prob*100:.1f}% chance of approval vs {(1-approve_prob)*100:.1f}% chance of rejection")

        st.markdown("**Key derived indicators**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Income", f"₹{applicant_income + coapplicant_income:,.0f}")
        m2.metric("Monthly Installment", f"₹{loan_amount / (loan_term or 1):,.0f}")
        m3.metric("Collateral / Loan Ratio", f"{collateral_value / (loan_amount or 1):.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("See raw applicant data sent to the model"):
        st.dataframe(input_df, width='stretch')
else:
        st.info("👆 Fill in the applicant details across the tabs above, then click **Evaluate Loan Application**.")














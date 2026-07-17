# ==========================================================
# streamlit_app.py
# PART - 1
# ==========================================================

import streamlit as st
from predict import predict

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
    max-width:1200px;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#E53935;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:#666666;
    margin-bottom:30px;
}

.section{
    background:#f8f9fa;
    padding:20px;
    border-radius:15px;
    border:1px solid #e5e5e5;
    margin-bottom:25px;
}

.section-title{
    font-size:24px;
    font-weight:bold;
    color:#E53935;
    margin-bottom:20px;
}

.stButton>button{
    width:100%;
    height:60px;
    font-size:22px;
    font-weight:bold;
    border-radius:12px;
}

div[data-baseweb="select"]{
    border-radius:10px;
}

input{
    border-radius:10px !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="title">❤️ Heart Disease Multi-Class Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Enter the patient information and click Predict.</div>',
    unsafe_allow_html=True
)

# ==========================================================
# INPUT SECTION
# ==========================================================

st.markdown(
    '<div class="section-title">🩺 Patient Information</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)

with left:

    age = st.number_input(
        "1. Age",
        min_value=1,
        max_value=120,
        value=56
    )

    sex = st.selectbox(
        "2. Sex",
        [0,1],
        format_func=lambda x:"Female" if x==0 else "Male"
    )

    cp = st.selectbox(
        "3. Chest Pain Type (cp)",
        [0,1,2,3]
    )

    trestbps = st.number_input(
        "4. Resting Blood Pressure",
        min_value=50,
        max_value=250,
        value=140
    )

    chol = st.number_input(
        "5. Cholesterol",
        min_value=50,
        max_value=700,
        value=250
    )

    fbs = st.selectbox(
        "6. Fasting Blood Sugar",
        [0,1],
        format_func=lambda x:"No" if x==0 else "Yes"
    )

    restecg = st.selectbox(
        "7. Rest ECG",
        [0,1,2]
    )

with right:

    thalach = st.number_input(
        "8. Maximum Heart Rate",
        min_value=50,
        max_value=250,
        value=150
    )

    exang = st.selectbox(
        "9. Exercise Induced Angina",
        [0,1],
        format_func=lambda x:"No" if x==0 else "Yes"
    )

    oldpeak = st.number_input(
        "10. Old Peak",
        min_value=0.0,
        max_value=10.0,
        value=1.2,
        step=0.1
    )

    slope = st.selectbox(
        "11. Slope",
        [0,1,2]
    )

    ca = st.selectbox(
        "12. Number of Major Vessels (CA)",
        [0,1,2,3,4]
    )

    thal = st.selectbox(
        "13. Thal",
        [0,1,2,3]
    )

st.markdown("<br>", unsafe_allow_html=True)

predict_btn = st.button(
    "🔍 Predict Heart Disease",
    use_container_width=True
)

# ==================== END PART-1 ===================


# ==========================================================
# PART - 2
# Prediction + Result
# ==========================================================

if predict_btn:

    values = [
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal,
    ]

    try:

        result = predict(values)

        st.markdown("---")

        st.success("✅ Prediction Completed Successfully")

        # ======================================================
        # RESULT CARDS
        # ======================================================

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                label="Predicted Class",
                value=result["class_index"]
            )

        with c2:
            st.metric(
                label="Disease",
                value=result["disease"]
            )

        with c3:
            st.metric(
                label="Confidence",
                value=f"{result['confidence']:.2f}%"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ======================================================
        # TOP-2 PREDICTIONS
        # ======================================================

        st.subheader("🏆 Top 2 Predictions")

        top1 = result["top2"][0]
        top2 = result["top2"][1]

        t1, t2 = st.columns(2)

        with t1:

            st.info(
                f"""
### 🥇 First Prediction

**Disease :** {top1['disease']}

**Confidence :** {top1['confidence']:.2f}%
"""
            )

        with t2:

            st.warning(
                f"""
### 🥈 Second Prediction

**Disease :** {top2['disease']}

**Confidence :** {top2['confidence']:.2f}%
"""
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ======================================================
        # PROBABILITY TABLE
        # ======================================================

        st.subheader("📊 Class Probabilities")

        probability_table = []

        for disease, prob in result["probabilities"].items():

            probability_table.append(
                {
                    "Disease": disease,
                    "Probability (%)": f"{prob:.4f}"
                }
            )

        st.table(probability_table)

        st.markdown("---")

        st.caption(
            "Heart Disease Multi-Class Prediction System | CNN + Feature Engineering"
        )

    except Exception as e:

        st.error("Prediction Failed")

        st.exception(e)


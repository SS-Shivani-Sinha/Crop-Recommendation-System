import streamlit as st
import pandas as pd
import pickle


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CropAI - Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        180deg,
        #f0fdf4 0%,
        #f8fafc 50%,
        #ffffff 100%
    );
}


/* ================= HERO ================= */

.hero {
    background: linear-gradient(
        135deg,
        #166534,
        #16a34a,
        #22c55e
    );
    padding: 45px 25px;
    border-radius: 25px;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(22, 101, 52, 0.20);
}

.hero-icon {
    font-size: 55px;
}

.hero-title {
    color: white !important;
    font-size: 52px !important;
    font-weight: 800 !important;
    margin: 0 !important;
}

.hero-subtitle {
    color: white !important;
    font-size: 23px !important;
    font-weight: 600 !important;
    margin-top: 8px !important;
}

.hero-description {
    color: #f0fdf4 !important;
    font-size: 17px !important;
    margin-top: 15px !important;
}


/* ================= INFORMATION CARDS ================= */

.info-card {
    background: #ffffff;
    padding: 25px 15px;
    border-radius: 18px;
    text-align: center;
    min-height: 125px;
    border: 1px solid #bbf7d0;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.08);
}

.info-number {
    color: #166534 !important;
    font-size: 25px !important;
    font-weight: 800 !important;
    margin: 0 !important;
}

.info-text {
    color: #4b5563 !important;
    font-size: 15px !important;
    margin-top: 8px !important;
}


/* ================= SECTION TITLE ================= */

.section-title {
    color: #166534 !important;
    font-size: 28px !important;
    font-weight: 800 !important;
    margin-top: 30px !important;
    margin-bottom: 8px !important;
}


/* ================= INPUT LABELS ================= */

[data-testid="stNumberInput"] label p {
    color: #14532d !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}


/* ================= INPUT BOXES ================= */

[data-testid="stNumberInput"] input {
    color: #111827 !important;
    background-color: #ffffff !important;
    border: 2px solid #bbf7d0 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}


/* ================= BUTTON ================= */

.stButton > button {
    width: 100%;
    min-height: 58px;
    border-radius: 15px;
    font-size: 18px;
    font-weight: 800;
    background: linear-gradient(
        135deg,
        #15803d,
        #22c55e
    ) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 7px 18px rgba(22, 163, 74, 0.25);
}

.stButton > button:hover {
    background: linear-gradient(
        135deg,
        #166534,
        #16a34a
    ) !important;
    color: white !important;
}


/* ================= RESULT ================= */

.result-box {
    background: linear-gradient(
        135deg,
        #ecfdf5,
        #dcfce7
    );
    border: 2px solid #22c55e;
    border-radius: 22px;
    padding: 30px 20px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 10px 30px rgba(34, 197, 94, 0.15);
}

.result-icon {
    font-size: 48px;
}

.result-title {
    color: #166534 !important;
    font-size: 24px !important;
    font-weight: 800 !important;
    margin-top: 5px !important;
}

.crop-name {
    color: #14532d !important;
    font-size: 48px !important;
    font-weight: 900 !important;
    margin-top: 8px !important;
}

.result-description {
    color: #374151 !important;
    font-size: 16px !important;
    margin-top: 12px !important;
}


/* ================= ABOUT ================= */

.about-box {
    background: #ffffff;
    border-radius: 18px;
    padding: 25px;
    border: 1px solid #dcfce7;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.06);
}

.about-heading {
    color: #166534 !important;
    font-size: 22px !important;
    font-weight: 800 !important;
}

.about-text {
    color: #4b5563 !important;
    font-size: 16px !important;
}


/* ================= FOOTER ================= */

.footer {
    text-align: center;
    color: #6b7280;
    padding: 30px 10px;
}


/* ================= MOBILE ================= */

@media (max-width: 768px) {

    .hero {
        padding: 30px 15px;
        border-radius: 20px;
    }

    .hero-icon {
        font-size: 45px;
    }

    .hero-title {
        font-size: 38px !important;
    }

    .hero-subtitle {
        font-size: 18px !important;
    }

    .hero-description {
        font-size: 15px !important;
    }

    .section-title {
        font-size: 23px !important;
    }

    .crop-name {
        font-size: 38px !important;
    }

}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_models():

    with open("model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("standscaler.pkl", "rb") as file:
        standard_scaler = pickle.load(file)

    with open("minmaxscaler.pkl", "rb") as file:
        minmax_scaler = pickle.load(file)

    return model, standard_scaler, minmax_scaler


# ============================================================
# LOAD MODELS
# ============================================================

try:

    model, sc, ms = load_models()

except Exception as e:

    st.error("Unable to load the trained model files.")

    st.write("Make sure these files are present in the project folder:")

    st.code("""
model.pkl
standscaler.pkl
minmaxscaler.pkl
""")

    st.stop()


# ============================================================
# HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">
<div class="hero-icon">🌱</div>
<div class="hero-title">CropAI</div>
<div class="hero-subtitle">Smart Crop Recommendation System</div>
<div class="hero-description">Get a suitable crop recommendation using soil and environmental conditions.</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# INFORMATION CARDS
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.markdown("""
<div class="info-card">
<div class="info-number">🌾 22</div>
<div class="info-text">Supported Crops</div>
</div>
""", unsafe_allow_html=True)


with col2:

    st.markdown("""
<div class="info-card">
<div class="info-number">🤖 Random Forest</div>
<div class="info-text">Machine Learning Model</div>
</div>
""", unsafe_allow_html=True)


with col3:

    st.markdown("""
<div class="info-card">
<div class="info-number">📊 7</div>
<div class="info-text">Input Parameters</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# INPUT SECTION
# ============================================================

st.markdown(
    '<div class="section-title">🌱 Enter Soil & Environmental Conditions</div>',
    unsafe_allow_html=True
)

st.write(
    "Provide the following values to get a suitable crop recommendation."
)


# ============================================================
# INPUT ROW 1
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    nitrogen = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        value=50.0,
        step=0.1
    )


with col2:

    phosphorus = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        value=50.0,
        step=0.1
    )


with col3:

    potassium = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        value=50.0,
        step=0.1
    )


# ============================================================
# INPUT ROW 2
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        value=25.0,
        step=0.1
    )


with col2:

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        step=0.1
    )


with col3:

    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        step=0.1
    )


# ============================================================
# INPUT ROW 3
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        value=100.0,
        step=0.1
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.write("")

if st.button("🌾  RECOMMEND BEST CROP"):

    try:

        # ----------------------------------------------------
        # CREATE INPUT DATA
        # ----------------------------------------------------

        input_data = pd.DataFrame(
            [[
                nitrogen,
                phosphorus,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall
            ]],
            columns=[
                "N",
                "P",
                "K",
                "temperature",
                "humidity",
                "ph",
                "rainfall"
            ]
        )


        # ----------------------------------------------------
        # APPLY SCALERS
        # ----------------------------------------------------

        minmax_scaled = ms.transform(input_data)

        final_input = sc.transform(minmax_scaled)


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        prediction = model.predict(final_input)

        predicted_value = prediction[0]


        # ----------------------------------------------------
        # CROP MAPPING
        #
        # This follows the common Crop Recommendation
        # dataset label encoding order.
        # ----------------------------------------------------

        crop_dict = {

            0: "Apple",
            1: "Banana",
            2: "Blackgram",
            3: "Chickpea",
            4: "Coconut",
            5: "Coffee",
            6: "Cotton",
            7: "Grapes",
            8: "Jute",
            9: "Kidneybeans",
            10: "Lentil",
            11: "Maize",
            12: "Mango",
            13: "Mothbeans",
            14: "Mungbean",
            15: "Muskmelon",
            16: "Orange",
            17: "Papaya",
            18: "Pigeonpeas",
            19: "Pomegranate",
            20: "Rice",
            21: "Watermelon"

        }


        # ----------------------------------------------------
        # CONVERT PREDICTION TO CROP NAME
        # ----------------------------------------------------

        try:

            crop = crop_dict[int(predicted_value)]

        except (ValueError, TypeError, KeyError):

            crop = str(predicted_value)


        # ----------------------------------------------------
        # SHOW RESULT
        # ----------------------------------------------------

        st.markdown("---")

        st.markdown(
            f"""
<div class="result-box">
<div class="result-icon">🌾</div>
<div class="result-title">Recommended Crop</div>
<div class="crop-name">{crop}</div>
<div class="result-description">Based on the soil and environmental conditions you provided, <b>{crop}</b> is the recommended crop.</div>
</div>
""",
            unsafe_allow_html=True
        )


        st.success(
            f"🌱 Crop recommendation generated successfully: {crop}"
        )


    except Exception as e:

        st.error("Something went wrong while generating the prediction.")

        st.exception(e)


# ============================================================
# ABOUT SECTION
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🤖 About CropAI</div>',
    unsafe_allow_html=True
)


st.markdown("""
<div class="about-box">
<div class="about-heading">How does CropAI work?</div>

<p class="about-text">
CropAI is a machine learning based crop recommendation system.
It analyzes soil and environmental conditions and recommends a
suitable crop.
</p>

<p class="about-text"><b>The system uses seven parameters:</b></p>

<ul class="about-text">
<li>Nitrogen (N)</li>
<li>Phosphorus (P)</li>
<li>Potassium (K)</li>
<li>Temperature</li>
<li>Humidity</li>
<li>Soil pH</li>
<li>Rainfall</li>
</ul>

<p class="about-text">
A trained Random Forest machine learning model processes these
parameters and generates the crop recommendation.
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

<hr>

<p>🌱 <b>CropAI</b></p>

<p>Machine Learning Crop Recommendation System</p>

<p>Built using Python • Pandas • Scikit-learn • Streamlit</p>

</div>
""", unsafe_allow_html=True)
import streamlit as st   # type: ignore

from streamlit_folium import st_folium   # type: ignore
import folium   # type: ignore
from folium.features import CustomIcon   # type: ignore
from utils.weather import get_weather_data  
from geopy.geocoders import Nominatim   # type: ignore
import matplotlib.pyplot as plt   # type: ignore
from datetime import datetime, timedelta  
import matplotlib.dates as mdates   # type: ignore
import random  
import numpy as np  
from tensorflow.keras.models import load_model as keras_load_model  # type: ignore # renamed to avoid conflict
from tensorflow.keras.preprocessing import image   # type: ignore
import os  
import pickle
import pandas as pd
from folium.plugins import Draw # type: ignore
from PIL import Image
# your login.py file
import streamlit as st # type: ignore
# Import the login function

st.set_page_config(page_title="Mosquito Risk Predictor", layout="centered")


# Custom CSS for background

# Custom CSS for black background
st.markdown(
    """
    <style>
    .stApp {
        background-color: #000000; /* Solid black base */
        background-image: linear-gradient(to bottom right, #000000, #434343); /* Black → Dark Gray gradient */
    }
    </style>
    """,
    unsafe_allow_html=True
)
# Add this at the top (after imports)

# Custom CSS for styling
st.markdown(
    """
    <style>
    /* Headings */
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #ffffff !important;  /* force white */
        font-weight: bold !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Mosquito Risk Predictor", layout="wide")

# ------------------ INIT SESSION STATE ------------------
if "show_map" not in st.session_state:
    st.session_state.show_map = False
if "show_camera" not in st.session_state:
    st.session_state.show_camera = False

# ------------------ CUSTOM CSS ------------------
st.markdown("""
    <style>
        /* Main Background & Text */
        body, .main {
            background: linear-gradient(135deg, #0d0d0d, #1a1a1a);
            color: #ffffff;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }

        /* Headings */
        h1, h2, h3 {
            color: #ffffff;
            font-weight: bold;
        }

        /* Risk Cards */
        .risk-card {
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            font-size: 20px;
            font-weight: bold;
            margin-bottom: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.5);
            color: #ffffff; /* ensure text inside cards is white */
        }
        .risk-high {
            background: linear-gradient(145deg, #660000, #ff1a1a);
            color: #ffffff;
        }
        .risk-medium {
            background: linear-gradient(145deg, #cc9900, #ffcc00);
            color: #ffffff;
        }
        .risk-low {
            background: linear-gradient(145deg, #003300, #33cc33);
            color: #ffffff;
        }

        /* Badges */
        .badge {
            display: inline-block;
            padding: 6px 14px;
            margin: 4px;
            border-radius: 20px;
            font-size: 14px;
            font-weight: bold;
            color: #ffffff;
            box-shadow: 0 2px 6px rgba(0,0,0,0.4);
        }
        .badge-red { background-color: #ff4d4d; }
        .badge-yellow { background-color: #ffaa00; }
        .badge-green { background-color: #33cc33; }

        /* Precaution List */
        .precaution {
            padding: 8px;
            border-bottom: 1px solid #333;
            font-size: 15px;
            line-height: 1.5;
            color: #ffffff;
        }

        /* Divider */
        hr {
            border: none;
            height: 2px;
            background: #ff4d4d;
            margin: 20px 0;
        }

        /* Weather Data Card */
        .weather-card {
            background: #1a1a1a;
            padding: 14px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.5);
            margin-bottom: 12px;
            color: #ffffff;  /* changed from #ccc */
        }
        .metric-label {
            font-size: 14px;
            color: #ffffff;  /* changed from #ccc */
        }
        .metric-value {
            font-size: 18px;
            font-weight: bold;
            color: #ff4d4d;
        }

        /* Location Button */
        div[data-testid="stButton"] button {
            background: none !important;
            border: none !important;
            padding: 0 !important;
            margin: 0 8px 0 0 !important;
        }
        div[data-testid="stButton"] button::after {
            content: url('https://maps.gstatic.com/mapfiles/api-3/images/spotlight-poi2.png');
            display: inline-block;
            width: 22px;
            height: 22px;
        }
    </style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("""
    <div style="background-color:#1a1a1a;padding:15px;border-radius:10px;box-shadow: 0 0 15px #ff4d4d;">
        <h1 style="text-align:center;">🦟 Mosquito Risk Predictor</h1>
    </div>
""", unsafe_allow_html=True)

# ------------------ MODEL LOADING ------------------
@st.cache_resource
def load_pickle_model():
    for path in ["../model/mosquito_model.pkl", "model/mosquito_model.pkl", "mosquito_model.pkl"]:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    return None

model = load_pickle_model()

@st.cache_resource
def load_image_model():
    for path in ["../model/mosquito_image_model.h5", "model/mosquito_image_model.h5", "mosquito_image_model.h5"]:
        if os.path.exists(path):
            return keras_load_model(path)
    return None

image_model = load_image_model()
class_names = ["Clean Area", "Stagnant Water", "Vegetation"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = image_model.predict(img_array)
    predicted_class = prediction.argmax(axis=1)[0]
    return class_names[predicted_class]

def predict_risk_from_weather(weather_dict):
    if model is not None:
        row = {
            "tempmax": weather_dict["tempmax"],
            "tempmin": weather_dict["tempmin"],
            "humidity": weather_dict["humidity"],
            "precip": weather_dict.get("precip", weather_dict.get("precipitation", 0)),
            "windspeed": weather_dict["windspeed"],
            "cloudcover": weather_dict["cloudcover"],
        }
        X = pd.DataFrame([row])
        try:
            y = model.predict(X)[0]
            if isinstance(y, str):
                return y.capitalize()
            return {0: "Low", 1: "Medium", 2: "High"}.get(int(y), "Medium")
        except Exception as e:
            st.warning(f"Model prediction failed ({e}). Using a rule-based estimate.")
    score = 0
    if weather_dict["tempmax"] >= 32: score += 1
    if weather_dict["humidity"] >= 80: score += 1
    if weather_dict.get("precipitation", 0) >= 10 or weather_dict.get("precip", 0) >= 10: score += 1
    if weather_dict["windspeed"] <= 10: score += 1
    return "High" if score >= 3 else ("Medium" if score == 2 else "Low")

# ------------------ INPUT SECTION ------------------
st.subheader("📍 Enter your location")
col1, col2,  = st.columns(2)

with col1:
    place = st.text_input("Type a place:", "")

with col2:
    if st.button(" ", help="Pick location on map"):
        st.session_state.show_map = not st.session_state.show_map

lat = lon = None


# ------------------ MAP SECTION ------------------
if st.session_state.show_map:
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🗺️ Mark your location on the map")

    default_lat, default_lon = 20.5937, 78.9629
    m = folium.Map(location=[default_lat, default_lon], zoom_start=5, tiles="cartodb dark_matter")

    Draw( export=False,
        position="topleft",
        draw_options={
            "polyline": False, "polygon": False, "rectangle": False,
            "circle": False, "circlemarker": False, "marker": True
        },
        edit_options={"edit": True, "remove": True}
    ).add_to(m)

    click_info = st_folium(m, width=700, height=450)

    if click_info and click_info.get("last_clicked"):
        lat = click_info["last_clicked"]["lat"]
        lon = click_info["last_clicked"]["lng"]

        pin = CustomIcon(
            "https://maps.gstatic.com/mapfiles/api-3/images/spotlight-poi2.png",
            icon_size=(24, 24),
            icon_anchor=(12, 24)
        )
        m2 = folium.Map(location=[lat, lon], zoom_start=10, tiles="cartodb dark_matter")
        folium.Marker([lat, lon], popup=f"Selected: {lat:.2f}, {lon:.2f}", icon=pin, draggable=True).add_to(m2)
        st_folium(m2, width=700, height=450)
        st.success(f"📍 Map location selected: {lat:.2f}, {lon:.2f}")

    elif click_info and click_info.get("last_active_drawing"):
        coords = click_info["last_active_drawing"]["geometry"]["coordinates"]
        lon, lat = coords
        pin = CustomIcon(
            "https://maps.gstatic.com/mapfiles/api-3/images/spotlight-poi2.png",
            icon_size=(24, 24),
            icon_anchor=(12, 24)
        )
        m2 = folium.Map(location=[lat, lon], zoom_start=10, tiles="cartodb dark_matter")
        folium.Marker([lat, lon], popup=f"Selected: {lat:.2f}, {lon:.2f}", icon=pin, draggable=True).add_to(m2)
        st_folium(m2, width=700, height=450)
        st.success(f"📍 Map location selected: {lat:.2f}, {lon:.2f}")
# ------------------ IMAGE PREDICTION SECTION ------------------

st.markdown("<hr>", unsafe_allow_html=True)
st.subheader("📷 Upload Image")

# Small button-like uploader (camera or gallery)
uploaded_file = st.file_uploader(
    "Take Photo",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    label_visibility="collapsed"  # hides default label
)

if uploaded_file is not None:

    # Preprocess image for your model
    img = image.load_img(uploaded_file, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = image_model.predict(img_array)
    predicted_class = prediction.argmax(axis=1)[0]

    class_names = ["Clean Area", "Stagnant Water", "Vegetation"]

    # Show preview + result
    st.image(uploaded_file, caption="Uploaded", use_column_width=True)
    result = st.success(f"Prediction: **{class_names[predicted_class]}**")
    
     # Decide risk level from image
    if result == "Stagnant Water":
            image_risk = "High"
    elif result == "Vegetation":
            image_risk = "Medium"
    else:
            image_risk = "Low"

        # Show risk card
    risk_class = f"risk-{image_risk.lower()}"
    st.markdown(f"<div class='risk-card {risk_class}'>Image Risk: {image_risk} 🦟</div>", unsafe_allow_html=True)

        # Show precautions based on image risk
    precautions = {
            "Low": ["🛏️ Use mosquito nets while sleeping.", "🪟 Close windows before evening.", "💧 Avoid stagnant water nearby.", "🧴 Use mosquito-repellent creams.", "👕 Wear light-colored clothes.", "🧹 Clean your surroundings.", "🌿 Use herbal repellents."],
            "Medium": ["🦟 Use mosquito repellents and coils.", "🪟 Install mosquito mesh on windows.", "🌱 Drain water from plant trays.", "👕 Wear full-sleeve clothes.", "🌅 Avoid going out during dawn/dusk.", "🏡 Keep surroundings dry.", "🩺 Stay alert to fever symptoms."], 
            "High": ["🏥 Seek medical attention for fever.", "💧 Do not let water stagnate.", "🪰 Use insecticide sprays.", "🛏️ Sleep under mosquito nets.", "🧹 Keep environment clean.", "🚫 Avoid visiting mosquito-prone areas.", "⚡ Use mosquito zappers."]

        }
    st.subheader("✅ Precautions Based on Image")
    for p in precautions[image_risk]:
            st.markdown(f"<div class='precaution'>{p}</div>", unsafe_allow_html=True)

# class names (must match your training order)
class_names = ["Clean Area", "Stagnant Water", "Vegetation"]

def predict_image_with_pie(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction (probabilities for each class)
    prediction = image_model.predict(img_array)[0]

    # Get top 3 classes
    top_indices = prediction.argsort()[-3:][::-1]
    top_classes = [class_names[i] for i in top_indices]
    top_probs = [prediction[i] for i in top_indices]

    # 🎨 Colorful palette
    colors = ["#4CAF50", "#FF9800", "#2196F3"]

    # Create pie chart
    fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0d0d0d")
    wedges, texts, autotexts = ax.pie(
        top_probs,
        labels=top_classes,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        shadow=True,
        textprops={'fontsize': 10, 'color': 'white'}
    )

    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")

    ax.set_title("🌍 Top 3 Predictions", fontsize=14, fontweight="bold", color="#ff4d4d")

    st.pyplot(fig)
    if uploaded_file is not None:
    # Save uploaded image temporarily
      with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Run prediction
    predict_image_with_pie("temp.jpg")
     


# ------------------ PLACE HANDLING ------------------
if place and not lat:
    geolocator = Nominatim(user_agent="mosquito_app")
    location = geolocator.geocode(place)
    if location:
        lat, lon = location.latitude, location.longitude
        st.success(f"📍 Location found: {lat:.2f}, {lon:.2f}")
    else:
        st.warning("⚠️ Could not find that place. Please try map option.")

# ------------------ OUTPUT SECTION ------------------
if lat and lon:
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🌦️ Weather Report")
    weather = get_weather_data(lat, lon)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='weather-card'><div class='metric-label'>🌡️ Temp Max</div><div class='metric-value'>{weather['tempmax']} °C</div></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='weather-card'><div class='metric-label'>🌧️ Precipitation</div><div class='metric-value'>{weather.get('precipitation', weather.get('precip', 0))} mm</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='weather-card'><div class='metric-label'>🌡️ Temp Min</div><div class='metric-value'>{weather['tempmin']} °C</div></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='weather-card'><div class='metric-label'>🌬️ Windspeed</div><div class='metric-value'>{weather['windspeed']} km/h</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='weather-card'><div class='metric-label'>💧 Humidity</div><div class='metric-value'>{weather['humidity']}%</div></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='weather-card'><div class='metric-label'>☁️ Cloudcover</div><div class='metric-value'>{weather['cloudcover']}%</div></div>", unsafe_allow_html=True)

    # ------------------ RISK LEVEL ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🚨 Mosquito Risk Level")
    risk_level = predict_risk_from_weather(weather)
    risk_class = f"risk-{risk_level.lower()}"
    st.markdown(f"<div class='risk-card {risk_class}'>Risk: {risk_level} 🦟</div>", unsafe_allow_html=True)

    # ------------------ 3-DAY FORECAST ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("📅 3-Day Mosquito Risk Forecast")
    days = ["Tomorrow", "Day After Tomorrow", "In 3 Days"]
    cols = st.columns(3)
    for i, d in enumerate(days):
        with cols[i]:
            rl = random.choice(["Low", "Medium", "High"])
            rc = f"risk-{rl.lower()}"
            st.markdown(f"<div class='risk-card {rc}'>{d}: {rl}</div>", unsafe_allow_html=True)

    # ------------------ DISEASES ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🦠 Common Mosquito-borne Diseases")
    st.markdown("""
        <span class="badge badge-red">Dengue</span>
        <span class="badge badge-yellow">Malaria</span>
        <span class="badge badge-green">Chikungunya</span>
    """, unsafe_allow_html=True)

    # ------------------ PRECAUTIONS ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("✅ Precautions to Follow")
    precautions = {
        "Low": ["🛏️ Use mosquito nets while sleeping.", "🪟 Close windows before evening.", "💧 Avoid stagnant water nearby.", "🧴 Use mosquito-repellent creams.", "👕 Wear light-colored clothes.", "🧹 Clean your surroundings.", "🌿 Use herbal repellents."],
        "Medium": ["🦟 Use mosquito repellents and coils.", "🪟 Install mosquito mesh on windows.", "🌱 Drain water from plant trays.", "👕 Wear full-sleeve clothes.", "🌅 Avoid going out during dawn/dusk.", "🏡 Keep surroundings dry.", "🩺 Stay alert to fever symptoms."],
        "High": ["🏥 Seek medical attention for fever.", "💧 Do not let water stagnate.", "🪰 Use insecticide sprays.", "🛏️ Sleep under mosquito nets.", "🧹 Keep environment clean.", "🚫 Avoid visiting mosquito-prone areas.", "⚡ Use mosquito zappers."]
    }
    for p in precautions[risk_level]:
        st.markdown(f"<div class='precaution'>{p}</div>", unsafe_allow_html=True)

    # ------------------ GRAPH ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("📊 7-Day Mosquito Risk Trend")
    dates = [datetime.now() - timedelta(days=i) for i in range(6, -1, -1)]
    risks = [random.randint(10, 90) for _ in range(7)]

    fig, ax = plt.subplots(figsize=(4.0, 2.0), facecolor="#0d0d0d")
    ax.bar(dates, risks, color="#ff4d4d", alpha=0.85, edgecolor="white", width=0.45)
    ax.set_facecolor("#1a1a1a")
    ax.set_xlabel("Date", color="white", fontsize=9)
    ax.set_ylabel("Risk (%)", color="white", fontsize=9)
    ax.set_title("Mosquito Risk (Last 7 Days)", color="#ff4d4d", fontsize=11)
    ax.tick_params(axis='x', colors='white', rotation=45, labelsize=8)
    ax.tick_params(axis='y', colors='white', labelsize=8)
    ax.grid(True, linestyle='--', alpha=0.35, color='gray')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    st.pyplot(fig)

    # ------------------ MULTI-LOCATION COMPARISON ------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("🌍 Compare Mosquito Risk in Multiple Locations")
    multi_places = st.text_input("Enter multiple places separated by commas (e.g., Chennai, Delhi, Mumbai)")
    if multi_places:
        mp_list = [p.strip() for p in multi_places.split(",")]
        cols = st.columns(len(mp_list))
        for i, pl in enumerate(mp_list):
            with cols[i]:
                rl = random.choice(["Low", "Medium", "High"])
                rc = f"risk-{rl.lower()}"
                st.markdown(f"<div class='risk-card {rc}'>{pl}: {rl}</div>", unsafe_allow_html=True)

else:
    st.info("Please enter a place or click 📍 for map.")
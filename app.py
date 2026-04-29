import streamlit as st
import pandas as pd
import pickle

# -------- PAGE CONFIG --------
st.set_page_config(page_title="Battery Health Predictor", layout="wide")

# -------- LOAD MODELS --------
reg_model = pickle.load(open("reg_model.pkl", "rb"))
clf_model = pickle.load(open("clf_model.pkl", "rb"))

# -------- FEATURE COLUMNS --------
feature_columns = [
    'device_age_months',
    'battery_capacity_mah',
    'avg_screen_on_hours_per_day',
    'avg_charging_cycles_per_week',
    'avg_battery_temp_celsius',
    'fast_charging_usage_percent',
    'overnight_charging_freq_per_week',
    'gaming_hours_per_week',
    'video_streaming_hours_per_week',
    'background_app_usage_level',
    'signal_strength_avg',
    'charging_habit_score',
    'usage_intensity_score',
    'thermal_stress_index'
]

# -------- TITLE --------
st.title("🔋 Battery Health Predictor")
st.markdown("### Get insights based on your phone usage")

st.divider()

# -------- INPUT FORM --------
with st.form("input_form"):

    st.subheader("📱 Device Info")

    col1, col2 = st.columns(2)
    with col1:
        device_age = st.number_input("Phone Age (months)", min_value=1, value=None)
        battery_capacity = st.number_input("Battery Capacity (mAh)", min_value=1000, value=None)
    with col2:
        screen_time = st.slider("Screen Time (hrs/day)", 0, 12)
        charging_cycles = st.slider("Charging Cycles/week", 0, 20)

    st.subheader("⚙️ Usage Pattern")

    col3, col4 = st.columns(2)
    with col3:
        gaming = st.slider("Gaming (hrs/week)", 0, 50)
        video = st.slider("Streaming (hrs/week)", 0, 50)
        background = st.selectbox("Background Apps", ["Low", "Medium", "High"])
    with col4:
        signal = st.selectbox("Signal Strength", ["Poor", "Moderate", "Good"])
        usage = st.slider("Usage Intensity (1 = Light, 10 = Heavy)", 1, 10)
        habit = st.slider("Charging Habits (1 = Poor, 10 = Excellent)", 1, 10)

    st.subheader("🔥 Battery Behavior")

    col5, col6 = st.columns(2)
    with col5:
        temp = st.selectbox("Phone Temperature", ["Cool", "Warm", "Hot"])
        thermal = st.selectbox("Overheating Frequency", ["Rarely", "Sometimes", "Often"])
    with col6:
        fast_charge = st.selectbox("Fast Charging", ["Rarely", "Sometimes", "Frequently"])
        overnight = st.slider("Overnight Charging (times/week)", 0, 7)

    submit = st.form_submit_button("🔍 Predict")

# -------- MAPPING --------
temp_map = {"Cool": 30, "Warm": 37, "Hot": 42}
fc_map = {"Rarely": 20, "Sometimes": 50, "Frequently": 90}
bg_map = {"Low": 0, "Medium": 1, "High": 2}
signal_map = {"Poor": 0, "Moderate": 1, "Good": 2}
thermal_map = {"Rarely": 2, "Sometimes": 5, "Often": 9}

# -------- PREDICTION --------
if submit:

    # -------- SMART VALIDATION --------
    missing = []

    if device_age is None:
        missing.append("Phone Age")

    if battery_capacity is None:
        missing.append("Battery Capacity")

    if screen_time == 0:
        missing.append("Screen Time")

    if charging_cycles == 0:
        missing.append("Charging Cycles")

    if missing:
        st.error(f"⚠️ Please fill: {', '.join(missing)}")

    else:
        # -------- CREATE INPUT --------
        input_dict = {
            'device_age_months': device_age,
            'battery_capacity_mah': battery_capacity,
            'avg_screen_on_hours_per_day': screen_time,
            'avg_charging_cycles_per_week': charging_cycles,
            'avg_battery_temp_celsius': temp_map[temp],
            'fast_charging_usage_percent': fc_map[fast_charge],
            'overnight_charging_freq_per_week': overnight,
            'gaming_hours_per_week': gaming,
            'video_streaming_hours_per_week': video,
            'background_app_usage_level': bg_map[background],
            'signal_strength_avg': signal_map[signal],
            'charging_habit_score': habit,
            'usage_intensity_score': usage,
            'thermal_stress_index': thermal_map[thermal]
        }

        input_df = pd.DataFrame([input_dict])
        input_df = input_df[feature_columns]

        # -------- PREDICT --------
        health = reg_model.predict(input_df)[0]
        action = clf_model.predict(input_df)[0]

        mapping = {
            0: 'Change Phone',
            1: 'Keep Using',
            2: 'Replace Battery'
        }

        # -------- OUTPUT --------
        st.divider()
        st.subheader("📊 Result")

        st.metric("Battery Health", f"{round(health, 2)} %")
        st.write(f"### 📱 {mapping[action]}")

        # -------- STATUS --------
        if health < 40:
            st.error("⚠️ Battery condition is critical!")
        elif health < 70:
            st.warning("⚠️ Battery is degrading")
        else:
            st.success("✅ Battery is in good condition")
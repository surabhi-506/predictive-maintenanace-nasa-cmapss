import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


st.set_page_config(
    page_title="Jet Engine RUL Predictor",
    page_icon="✈️",
    layout="wide"
)


st.markdown("""
    <style>
    .main {
        background-color: pink;
    }
    .stMetric {
        background-color: black;
        color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("✈️ Predictive Maintenance Dashboard")
st.markdown("### Real-time Estimation of Remaining Useful Life (RUL)")
st.markdown("---")



@st.cache_resource
def load_model():
    try:
        # This loads the "Winner" model you trained in train_model.py
        model = joblib.load('rul_model.pkl')
        return model
    except FileNotFoundError:
        return None


model = load_model()

if model is None:
    st.error("⚠️ Model file 'rul_model.pkl' not found! Please run 'train_model.py' first.")
    st.stop()


st.sidebar.header("🔧 Control Panel")
st.sidebar.info("Select an engine to simulate live sensor data.")


index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

try:

    try:
        df_test = pd.read_csv('data/test_FD001.txt', sep='\s+', header=None, names=col_names)
    except FileNotFoundError:
        df_test = pd.read_csv('test_FD001.txt', sep='\s+', header=None, names=col_names)
except Exception as e:
    st.sidebar.error(f"Error loading data: {e}")
    st.stop()


engine_ids = df_test['unit_nr'].unique()
selected_engine = st.sidebar.selectbox("Select Engine Unit ID", engine_ids)


engine_data = df_test[df_test['unit_nr'] == selected_engine]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"📊 Sensor Analysis: Engine #{selected_engine}")


    features = engine_data[sensor_names]
    predictions = model.predict(features)


    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(engine_data['time_cycles'], predictions, color='#ff4b4b', linewidth=2, label='Predicted RUL')
    ax.set_title(f"Degradation Pattern for Engine {selected_engine}", fontsize=14)
    ax.set_xlabel("Time (Cycles)", fontsize=12)
    ax.set_ylabel("Remaining Useful Life (Cycles)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    st.pyplot(fig)

with col2:
    st.subheader("🛠️ Health Status")

    # Get the latest prediction (the status "right now")
    current_rul = predictions[-1]
    current_cycle = engine_data['time_cycles'].max()

    # Color Logic
    if current_rul < 20:
        status_color = "red"
        status_text = "CRITICAL FAIL IMMINENT"
    elif current_rul < 50:
        status_color = "orange"
        status_text = "MAINTENANCE REQUIRED"
    else:
        status_color = "green"
        status_text = "HEALTHY"


    st.metric(label="Current Cycle", value=f"{current_cycle}")
    st.metric(label="Predicted RUL", value=f"{int(current_rul)} cycles", delta=f"{int(current_rul - 150)} from new")

    st.markdown(f"""
        <div style="background-color:{status_color}; padding:10px; border-radius:5px; text-align:center; color:white; font-weight:bold;">
            {status_text}
        </div>
    """, unsafe_allow_html=True)


with st.expander("🔎 View Raw Sensor Data"):
    st.dataframe(engine_data)
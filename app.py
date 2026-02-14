import streamlit as st
import pandas as pd
import plotly.express as px
import time
from openai import OpenAI
import os

# --- APP CONFIGURATION ---
st.set_page_config(page_title="AI ICU Monitor", layout="wide", page_icon="🏥")

# --- CSS FOR EMERGENCY FLASHING & ALERTS ---
st.markdown("""
<style>
    @keyframes flash {
        0% { background-color: #ffcccc; }
        50% { background-color: #ff0000; }
        100% { background-color: #ffcccc; }
    }
    .critical-alert {
        animation: flash 1s linear infinite;
        color: black;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        border: 2px solid darkred;
    }
    .metric-card {
        background-color: #E8F5E9;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #4CAF50;
    }
    .metric-card.abnormal {
        border-left: 5px solid #FF5722;
        background-color: #ffebe6;
    }
</style>
""", unsafe_allow_html=True)

# --- MOCK AI CLIENT (For demo purposes if no key provided) ---
class MockAIClient:
    def chat(self, *args, **kwargs):
        return type('obj', (object,), {
            'choices': [type('obj', (object,), {
                'message': type('obj', (object,), {
                    'content': "⚠️ **Simulated AI Diagnosis**:\n Patient showing signs of instability. \n\n**Suggested Actions:**\n1. Verify leads.\n2. Check responsiveness.\n3. (This is a fallback response. Enter API Key for live AI)." 
                })
            })],
            'usage': type('obj', (object,), {'total_tokens': 50, 'completion_tokens': 30, 'prompt_tokens': 20})
        })

# --- AI OBSERVABILITY TRACKER ---
class AIObservability:
    def __init__(self):
        if 'telemetry' not in st.session_state:
            st.session_state.telemetry = []

    def log(self, latency, tokens_in, tokens_out):
        st.session_state.telemetry.append({
            "timestamp": pd.Timestamp.now(),
            "latency_sec": latency,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out
        })

    def get_stats(self):
        if not st.session_state.telemetry:
            return 0, 0, 0
        df = pd.DataFrame(st.session_state.telemetry)
        return df['latency_sec'].mean(), df['input_tokens'].sum(), df['output_tokens'].sum()

# --- THE AGENT ---
def medical_agent(client, vitals, observability):
    """
    Analyzes vitals using LLM to suggest actions.
    """
    system_prompt = """
    You are an expert ICU Clinical Assistant AI. 
    Analyze the patient's vitals. 
    If they are abnormal, diagnose the potential condition (e.g., Sepsis, V-Tach, Respiratory Failure).
    Provide a checklist of IMMEDIATE actions for the nurse (e.g., Code Blue, specific drugs like Epinephrine or Amiodarone, Oxygen therapy).
    Be concise and action-oriented.
    """
    
    user_prompt = f"""
    Current Patient Vitals:
    - Heart Rate: {vitals['heart_rate_bpm']} bpm
    - BP: {vitals['bp_systolic_mmHg']}/{vitals['bp_diastolic_mmHg']} mmHg
    - SpO2: {vitals['spo2_percent']}%
    - Temp: {vitals['temperature_c']} C
    - ECG Rhythm: {vitals['ECG']}
    
    Diagnose and Suggest Nurse Actions:
    """

    start_time = time.time()
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo", # Or gpt-4
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        end_time = time.time()
        
        # Telemetry
        latency = round(end_time - start_time, 2)
        usage = response.usage
        observability.log(latency, usage.prompt_tokens, usage.completion_tokens)
        
        return response.choices[0].message.content, True
    except Exception as e:
        return f"AI Service Error: {str(e)}", False

# --- SIDEBAR CONFIG ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenAI API Key (Optional)", type="password")
    
    if api_key:
        client = OpenAI(api_key=api_key)
    else:
        st.warning("Using Mock AI. Enter Key for Real Intelligence.")
        client = MockAIClient() # Wrapper to simulate structure if needed or use bare Mock
        # Patching the mock structure to match OpenAI SDK for the demo
        if not api_key:
             client = type('obj', (object,), {'chat': type('obj', (object,), {'completions': MockAIClient()})})

    st.header("📂 Patient Data")
    patient_file = st.selectbox("Select Patient Record", ["patient_1.csv", "patient_2.csv", "patient_3.csv"])
    
    st.divider()
    st.header("📊 AI Observability")
    obs = AIObservability()
    avg_lat, tot_in, tot_out = obs.get_stats()
    st.metric("Avg Latency", f"{avg_lat:.2f}s")
    st.metric("Total Input Tokens", int(tot_in))
    st.metric("Total Output Tokens", int(tot_out))

# --- MAIN APP LOGIC ---

st.title("🏥 AI Based Patient Monitor & Diagnostic Agent")

# Load Data
try:
    df = pd.read_csv(patient_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
except FileNotFoundError:
    st.error("Data files not found. Please run the data generation script first.")
    st.stop()

# Time Slider Simulation
min_ts = df['timestamp'].min()
max_ts = df['timestamp'].max()

# Layout: Monitor on Left, AI Diagnosis on Right
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Real-Time Monitor")
    
    # Slider to simulate time passing
    curr_time = st.slider("Select Time (Minute)", min_value=min_ts.to_pydatetime(), max_value=max_ts.to_pydatetime(), format="HH:mm")
    
    # Get current slice
    current_vitals = df[df['timestamp'] == curr_time].iloc[0]
    
    # Rule-Based Thresholds for Visuals (Pre-screening)
    is_critical = False
    if (current_vitals['heart_rate_bpm'] > 120 or 
        current_vitals['heart_rate_bpm'] < 50 or 
        current_vitals['spo2_percent'] < 90 or 
        current_vitals['bp_systolic_mmHg'] < 90 or 
        "Tach" in current_vitals['ECG']):
        is_critical = True

    # 1. Display Vitals Cards
    m1, m2, m3, m4 = st.columns(4)
    
    def display_metric(col, label, value, unit, abnormal_condition):
        style = "abnormal" if abnormal_condition else ""
        col.markdown(f"""
        <div class="metric-card {style}">
            <small>{label}</small><br>
            <h3>{value} {unit}</h3>
        </div>
        """, unsafe_allow_html=True)

    display_metric(m1, "Heart Rate", current_vitals['heart_rate_bpm'], "bpm", current_vitals['heart_rate_bpm'] > 100)
    display_metric(m2, "Blood Pressure", f"{current_vitals['bp_systolic_mmHg']}/{current_vitals['bp_diastolic_mmHg']}", "mmHg", current_vitals['bp_systolic_mmHg'] < 90)
    display_metric(m3, "SpO2", current_vitals['spo2_percent'], "%", current_vitals['spo2_percent'] < 92)
    display_metric(m4, "Temp", current_vitals['temperature_c'], "°C", current_vitals['temperature_c'] > 37.0)
    
    st.markdown(f"**ECG Rhythm:** `{current_vitals['ECG']}`")

    # 2. Charts (History up to current time)
    history_df = df[df['timestamp'] <= curr_time]
    
    tab_a, tab_b = st.tabs(["Vitals Trends", "ECG Strip"])
    with tab_a:
        fig = px.line(history_df, x='timestamp', y=['heart_rate_bpm', 'spo2_percent', 'bp_systolic_mmHg'], title="Vitals Over Time")
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🤖 AI Diagnostic Agent")
    
    if is_critical:
        # Emergency Flashing UI
        st.markdown('<div class="critical-alert">🚨 ABNORMALITY DETECTED 🚨</div>', unsafe_allow_html=True)
        
        st.write("Analyzing patterns...")
        
        # Call the Agent
        diagnosis_text, success = medical_agent(client, current_vitals, obs)
        
        # Display AI Findings
        with st.chat_message("assistant", avatar="🩺"):
            st.markdown("### AI Clinical Assessment")
            st.markdown(diagnosis_text)
            
        st.error("Protocol: Notify Attending Physician Immediately.")
    else:
        st.success("Patient Stable. AI Monitoring active.")
        st.info("AI will trigger automatically if thresholds are breached.")
        
        # Manual Consult option
        if st.button("Consult AI for Routine Check"):
            diagnosis_text, success = medical_agent(client, current_vitals, obs)
            st.markdown(diagnosis_text)
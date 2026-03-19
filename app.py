
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# CONFIG 
st.set_page_config(
    page_title="AI Student Predictor",
    page_icon="🎓",
    layout="wide"
)

# GLASS CSS 
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #1f4037, #99f2c8);
}
.glass {
    background: rgba(255, 255, 255, 0.2);
    padding: 25px;
    border-radius: 20px;
    backdrop-filter: blur(15px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

#  LOAD MODEL
model = pickle.load(open("model.pkl", "rb"))

#  TITLE 
st.markdown("<div class='glass'>", unsafe_allow_html=True)
st.title("🎓 AI Student Math Score Predictor")
st.write("Kaggle Level Machine Learning Dashboard")
st.markdown("</div>", unsafe_allow_html=True)

st.divider()

#  INPUT 
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["male","female"])
    race = st.selectbox("Race", ["group A","group B","group C","group D","group E"])
    edu = st.selectbox("Parental Education",
                       ["bachelor's degree","some college","master's degree",
                        "associate's degree","high school","some high school"])

with col2:
    lunch = st.selectbox("Lunch", ["standard","free/reduced"])
    prep = st.selectbox("Test Preparation", ["none","completed"])
    reading = st.slider("Reading Score", 0,100,50)
    writing = st.slider("Writing Score", 0,100,50)

def preprocess():
    data = {
        "gender": gender,
        "race/ethnicity": race,
        "parental level of education": edu,
        "lunch": lunch,
        "test preparation course": prep,
        "reading score": reading,
        "writing score": writing
    }
    return pd.DataFrame([data])

#  PREDICT 
if st.button("🚀 Predict Student Performance"):

    pred = model.predict(preprocess())[0]

    st.success(f"📊 Predicted Math Score: {pred:.2f}")

    #  PERFORMANCE BAR 
    st.subheader("📈 Score Comparison")

    fig, ax = plt.subplots()
    sns.barplot(
        x=["Reading","Writing","Predicted Math"],
        y=[reading, writing, pred],
        palette="viridis",
        ax=ax
    )
    st.pyplot(fig)

    #  RADAR CHART 
    st.subheader("📊 Student Skill Radar")

    labels = np.array(["Reading","Writing","Math"])
    stats = np.array([reading, writing, pred])
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)

    stats = np.concatenate((stats,[stats[0]]))
    angles = np.concatenate((angles,[angles[0]]))

    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, stats)
    ax.fill(angles, stats, alpha=0.25)
    ax.set_thetagrids(angles[:-1]*180/np.pi, labels)

    st.pyplot(fig)

    # DISTRIBUTION 
    st.subheader("📉 Score Distribution Simulation")

    simulated = np.random.normal(pred, 10, 200)

    fig, ax = plt.subplots()
    sns.histplot(simulated, kde=True, color="purple")
    st.pyplot(fig)

    #  RESIDUAL STYLE 
    st.subheader("📌 Prediction Confidence")

    confidence = abs(pred - np.mean([reading, writing]))

    fig, ax = plt.subplots()
    sns.scatterplot(x=[reading, writing], y=[pred, pred])
    ax.axhline(pred, color='red')
    st.pyplot(fig)

#  FEATURE IMPORTANCE
st.divider()
st.subheader("📊 Feature Importance")

try:
    importance = model.named_steps["model"].coef_
    features = ["Reading Score","Writing Score"]

    fig, ax = plt.subplots()
    sns.barplot(x=importance[-2:], y=features, palette="coolwarm")
    st.pyplot(fig)

except:
    st.info("Feature importance not available")

st.markdown("Built by Ankit | Kaggle Level AI Project 🚀")
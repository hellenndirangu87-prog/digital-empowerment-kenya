import streamlit as st
import pandas as pd
import plotly.express as px
from textblob import TextBlob

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Digital Empowerment Kenya Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("🎯 Digital Empowerment Kenya – Training Outcomes Dashboard")
st.markdown("---")

# ---------------------------
# UPLOAD CSV
# ---------------------------
uploaded_file = st.file_uploader("sentiment_enhanced_dataset.csv", type="csv")

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.title()
    
    # Numeric conversion
    for col in ["Age"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Sentiment analysis
    if "Feedback" in df.columns:
        def get_sentiment(text):
            polarity = TextBlob(str(text)).sentiment.polarity
            if polarity > 0:
                return "Positive"
            elif polarity < 0:
                return "Negative"
            else:
                return "Neutral"
        df["Sentiment"] = df["Feedback"].apply(get_sentiment)
    
    return df

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.success(f"✅ Data loaded successfully! {len(df)} records found.")
    
    # ---------------------------
    # KPIs
    # ---------------------------
    st.subheader("📈 Key Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Participants", len(df))
    with col2:
        if "Employment Status" in df.columns:
            employed = (df["Employment Status"] == "Employed").sum()
            st.metric("Employed Participants", employed)
    with col3:
        if "Sentiment" in df.columns:
            positive = (df["Sentiment"] == "Positive").sum()
            st.metric("Positive Feedback", positive)
    
    st.markdown("---")
    
    # ---------------------------
    # Sidebar Filters
    # ---------------------------
    st.sidebar.header("Filter Options")
    df_filtered = df.copy()
    
    if "Gender" in df.columns:
        genders = st.sidebar.multiselect("Gender", options=df["Gender"].unique(), default=df["Gender"].unique())
        df_filtered = df_filtered[df_filtered["Gender"].isin(genders)]
    
    if "Age" in df.columns:
        min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
        age_range = st.sidebar.slider("Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age))
        df_filtered = df_filtered[(df_filtered["Age"] >= age_range[0]) & (df_filtered["Age"] <= age_range[1])]
    
    # ---------------------------
    # Raw & Cleaned Data Preview
    # ---------------------------
    st.subheader("📌 Raw Data Preview")
    st.dataframe(df.head(), height=200)
    
    st.subheader("✅ Cleaned Data Preview")
    df_clean = df_filtered.dropna()
    st.dataframe(df_clean.head(), height=200)
    
    st.markdown("---")
    
    # ---------------------------
    # Sentiment Analysis Chart
    # ---------------------------
    if "Sentiment" in df_clean.columns:
        st.subheader("📝 Feedback Sentiment Analysis")
        sentiment_count = df_clean["Sentiment"].value_counts().reset_index()
        sentiment_count.columns = ["Sentiment", "Count"]
        fig_sent = px.pie(
            sentiment_count,
            names="Sentiment",
            values="Count",
            color="Sentiment",
            color_discrete_map={"Positive": "green", "Neutral": "gray", "Negative": "red"},
            title="Sentiment Distribution"
        )
        st.plotly_chart(fig_sent, use_container_width=True)
        st.write("**Summary:** Shows participants’ overall sentiment. Positive feedback indicates satisfaction with the training program.")
    
    # ---------------------------
    # Employment Status
    # ---------------------------
    if "Employment Status" in df_clean.columns:
        st.subheader("💼 Employment Status Distribution")
        fig_emp = px.pie(df_clean, names="Employment Status", title="Employment Status After Training")
        st.plotly_chart(fig_emp, use_container_width=True)
        st.write("**Summary:** Shows distribution of participants’ employment after the training program.")
    
    # ---------------------------
    # Training Satisfaction
    # ---------------------------
    if "Training Satisfaction" in df_clean.columns:
        st.subheader("⭐ Training Satisfaction Levels")
        fig_sat = px.bar(
            df_clean,
            x="Training Satisfaction",
            color="Training Satisfaction",
            title="Training Satisfaction Levels",
            text_auto=True
        )
        st.plotly_chart(fig_sat, use_container_width=True)
        st.write("**Summary:** Indicates how satisfied participants were with the training sessions.")
    
    # ---------------------------
    # Age Distribution
    # ---------------------------
    if "Age" in df_clean.columns:
        st.subheader("📊 Age Distribution of Participants")
        fig_age = px.histogram(df_clean, x="Age", nbins=10, title="Age Distribution")
        st.plotly_chart(fig_age, use_container_width=True)
        st.write("**Summary:** Shows the distribution of participant ages attending the training program.")
    
    # ---------------------------
    # Skill Distribution (if exists)
    # ---------------------------
    if "Skill" in df_clean.columns:
        st.subheader("🛠 Skill Distribution")
        skill_count = df_clean["Skill"].value_counts().reset_index()
        skill_count.columns = ["Skill", "Count"]
        fig_skill = px.bar(
            skill_count,
            x="Skill",
            y="Count",
            color="Skill",
            title="Skill Distribution",
            text_auto=True
        )
        st.plotly_chart(fig_skill, use_container_width=True)
        st.write("**Summary:** Shows which digital skills participants learned most during the training.")
    
    st.markdown("---")
    
    # ---------------------------
    # Optional Raw Data Explorer
    # ---------------------------
    st.header("📋 Full Dataset")
    if st.checkbox("Show full dataset"):
        st.dataframe(df_clean, use_container_width=True)
    
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center'><p><strong>Developed by: [hellen ndirangu]</strong></p><p>Digital Empowerment Kenya Analytics Dashboard</p></div>",
        unsafe_allow_html=True
    )
    
else:
    st.info("Please upload your Google Forms CSV file to view the dashboard.")

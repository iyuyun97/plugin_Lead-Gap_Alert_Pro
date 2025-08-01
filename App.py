import streamlit as st
import pandas as pd
from rapidfuzz import process, fuzz
import plotly.express as px
from datetime import datetime
import numpy as np

# ---------------- CONFIGURATION ----------------
st.set_page_config(page_title="Lead-Gap Alert PRO+", layout="wide")

# ---------------- HEADER ----------------
st.title("Lead-Gap Alert PRO++")
st.markdown("""
**Identify potential website leads not yet in your CRM using multi-column fuzzy matching and smart prioritization.**

**Input:** Website Visitors and CRM Data  
**Output:** Potential new leads with match scores and follow-up priority suggestions.
""")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Upload Your Data")
web_data_file = st.sidebar.file_uploader("Website Visitors (CSV)", type=["csv"])
crm_data_file = st.sidebar.file_uploader("CRM Data (CSV)", type=["csv"])

threshold = st.sidebar.slider("Minimum Match Score Threshold", 50, 100, 85)

# ---------------- SESSION STATE ----------------
if "result_df" not in st.session_state:
    st.session_state.result_df = None
if "filtered_df" not in st.session_state:
    st.session_state.filtered_df = None
if "columns_to_match" not in st.session_state:
    st.session_state.columns_to_match = ["Company"]

# ---------------- UTILITY FUNCTIONS ----------------
def preprocess_text(value):
    if pd.isnull(value):
        return ""
    return str(value).lower().strip()

def preprocess_dataframe(df, columns):
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].apply(preprocess_text)
    return df

def validate_columns(df_web, df_crm, columns):
    return [col for col in columns if col not in df_web.columns or col not in df_crm.columns]

@st.cache_data(show_spinner=False)
def fuzzy_match(df_web, df_crm, keys, threshold):
    unmatched = []
    for idx, row in df_web.iterrows():
        scores = []
        for key in keys:
            query = str(row.get(key, ''))
            choices = df_crm[key].astype(str).tolist()
            best_match = process.extractOne(query, choices, scorer=fuzz.token_sort_ratio)
            score = best_match[1] if best_match else 0
            scores.append(score)
        avg_score = np.mean(scores)
        if avg_score < threshold:
            data = row.to_dict()
            data['Match Score'] = round(avg_score, 2)
            unmatched.append(data)
    return pd.DataFrame(unmatched)

def priority_label(score):
    if score < 60:
        return "High"
    elif score < 75:
        return "Medium"
    else:
        return "Low"

# ---------------- MAIN LOGIC ----------------
if web_data_file and crm_data_file:
    try:
        df_web = pd.read_csv(web_data_file)
        df_crm = pd.read_csv(crm_data_file)

        st.success(f"Data Loaded: Website = {df_web.shape[0]} rows | CRM = {df_crm.shape[0]} rows")

        common_columns = list(set(df_web.columns).intersection(df_crm.columns))
        if not common_columns:
            st.error("No common columns found between datasets.")
            st.stop()

        columns_to_match = st.multiselect(
            "Select Columns for Fuzzy Matching",
            options=common_columns,
            default=st.session_state.columns_to_match,
            key="columns_to_match"
        )

        # Preview raw data
        with st.expander("🔍 Preview Uploaded Data"):
            st.subheader("Website Visitors")
            st.dataframe(df_web, use_container_width=True, height=300)
            st.subheader("CRM Data")
            st.dataframe(df_crm, use_container_width=True, height=300)

        if st.button("Run Lead-Gap Analysis"):
            missing_cols = validate_columns(df_web, df_crm, columns_to_match)
            if missing_cols:
                st.error(f"Missing columns in data: {missing_cols}")
                st.stop()

            df_web_clean = preprocess_dataframe(df_web, columns_to_match)
            df_crm_clean = preprocess_dataframe(df_crm, columns_to_match)

            with st.spinner("Processing..."):
                result_df = fuzzy_match(df_web_clean, df_crm_clean, columns_to_match, threshold)

            if result_df.empty:
                st.success("All website visitors are already in the CRM.")
            else:
                result_df["Follow-Up Priority"] = result_df["Match Score"].apply(priority_label)
                st.session_state.result_df = result_df
                st.session_state.filtered_df = result_df
                st.success(f"{len(result_df)} potential leads identified.")
        
    except Exception as e:
        st.error(f"Error while processing: {e}")
else:
    st.info("Please upload both Website and CRM datasets to begin.")

# ---------------- DISPLAY RESULTS ----------------
if st.session_state.result_df is not None and not st.session_state.result_df.empty:
    st.subheader("Potential New Leads")
    st.dataframe(st.session_state.filtered_df, use_container_width=True, height=350)

    # Download button
    csv = st.session_state.filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Results as CSV", csv, "lead_gap_results.csv", "text/csv")

    # Summary charts
    st.subheader("Visual Summary")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(st.session_state.filtered_df, x="Match Score", nbins=20, title="Match Score Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "City" in st.session_state.filtered_df.columns:
            city_counts = st.session_state.filtered_df["City"].value_counts().head(10).reset_index()
            city_counts.columns = ["City", "Count"]
            fig = px.bar(city_counts, x="City", y="Count", title="Top 10 Cities (New Leads)")
            st.plotly_chart(fig, use_container_width=True)

    # Priority pie chart
    st.subheader("Follow-Up Priority Distribution")
    priority_count = st.session_state.filtered_df["Follow-Up Priority"].value_counts().reset_index()
    priority_count.columns = ["Priority", "Count"]
    fig = px.pie(priority_count, names="Priority", values="Count", title="Priority Breakdown")
    st.plotly_chart(fig, use_container_width=True)

    # Dynamic filters
    with st.expander("🔎 Additional Filters"):
        filter_col1, filter_col2 = st.columns(2)
        selected_city = filter_col1.selectbox(
            "Filter by City",
            options=["All"] + sorted(st.session_state.result_df["City"].dropna().unique().tolist())
        )
        selected_priority = filter_col2.selectbox(
            "Filter by Follow-Up Priority",
            options=["All"] + sorted(st.session_state.result_df["Follow-Up Priority"].unique().tolist())
        )

        filtered_df = st.session_state.result_df.copy()
        if selected_city != "All":
            filtered_df = filtered_df[filtered_df["City"] == selected_city]
        if selected_priority != "All":
            filtered_df = filtered_df[filtered_df["Follow-Up Priority"] == selected_priority]
        
        st.session_state.filtered_df = filtered_df

        st.markdown(f"**Filtered Results: {filtered_df.shape[0]} rows**")
        st.dataframe(filtered_df, use_container_width=True, height=300)

    st.caption(f"Analysis executed on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Set page configuration
st.set_page_config(page_title="Data Analysis Dashboard", layout="wide")

# Title
st.title("Data Analysis and Visualization Dashboard")

# Sidebar for navigation
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Upload Dataset", "Data Summary", "Visualization", "Missing Data", "Download Report", "About"])

# Initialize session state for dataframe
if 'df' not in st.session_state:
    st.session_state.df = None

# Function to validate CSV
def validate_csv(file):
    try:
        df = pd.read_csv(file)
        if df.empty:
            st.error("Uploaded file is empty.")
            return None
        return df
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

# Upload Dataset Section
if menu == "Upload Dataset":
    st.header("Upload Your Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        df = validate_csv(uploaded_file)
        if df is not None:
            st.session_state.df = df
            st.success("Dataset uploaded successfully!")
            st.subheader("Dataset Preview")
            st.dataframe(df.head())
            st.write(f"**Number of Rows:** {df.shape[0]}")
            st.write(f"**Number of Columns:** {df.shape[1]}")
            st.subheader("Data Types")
            st.write(df.dtypes)

# Data Summary Section
elif menu == "Data Summary":
    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state.df
        st.header("Data Summary")
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe())
        
        # Compute mean, median, std using NumPy
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.subheader("Numerical Column Statistics")
            for col in numeric_cols:
                mean_val = np.mean(df[col].dropna())
                median_val = np.median(df[col].dropna())
                std_val = np.std(df[col].dropna())
                st.write(f"**{col}:** Mean: {mean_val:.2f}, Median: {median_val:.2f}, Std Dev: {std_val:.2f}")
        else:
            st.warning("No numeric columns found.")
        
        st.subheader("Column Summaries")
        for col in df.columns:
            st.write(f"**{col}:** {df[col].dtype} - {df[col].nunique()} unique values")

# Visualization Section
elif menu == "Visualization":
    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state.df
        st.header("Data Visualization")
        viz_type = st.selectbox("Select Visualization Type", ["Histogram", "Bar Chart", "Box Plot", "Heatmap", "Scatter Plot", "Pairplot"])
        
        if viz_type == "Histogram":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = st.selectbox("Select Numeric Column", numeric_cols)
                fig, ax = plt.subplots()
                sns.histplot(df[col].dropna(), ax=ax)
                st.pyplot(fig)
            else:
                st.warning("No numeric columns found.")
        
        elif viz_type == "Bar Chart":
            cat_cols = df.select_dtypes(include=['object', 'category']).columns
            if len(cat_cols) > 0:
                col = st.selectbox("Select Categorical Column", cat_cols)
                fig, ax = plt.subplots()
                df[col].value_counts().plot(kind='bar', ax=ax)
                st.pyplot(fig)
            else:
                st.warning("No categorical columns found.")
        
        elif viz_type == "Box Plot":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = st.selectbox("Select Numeric Column", numeric_cols)
                fig, ax = plt.subplots()
                sns.boxplot(y=df[col].dropna(), ax=ax)
                st.pyplot(fig)
            else:
                st.warning("No numeric columns found.")
        
        elif viz_type == "Heatmap":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr = df[numeric_cols].corr()
                fig, ax = plt.subplots()
                sns.heatmap(corr, annot=True, ax=ax)
                st.pyplot(fig)
            else:
                st.warning("Need at least two numeric columns for correlation heatmap.")
        
        elif viz_type == "Scatter Plot":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                x_col = st.selectbox("Select X-axis Column", numeric_cols)
                y_col = st.selectbox("Select Y-axis Column", numeric_cols)
                fig, ax = plt.subplots()
                sns.scatterplot(x=df[x_col], y=df[y_col], ax=ax)
                st.pyplot(fig)
            else:
                st.warning("Need at least two numeric columns for scatter plot.")
        
        elif viz_type == "Pairplot":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                fig = sns.pairplot(df[numeric_cols].dropna())
                st.pyplot(fig)
            else:
                st.warning("Need at least two numeric columns for pairplot.")

# Missing Data Section
elif menu == "Missing Data":
    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state.df
        st.header("Missing Data Analysis")
        missing = df.isnull().sum()
        st.subheader("Missing Values per Column")
        st.dataframe(missing)
        
        # Heatmap for missing data
        fig, ax = plt.subplots()
        sns.heatmap(df.isnull(), cbar=False, ax=ax)
        st.pyplot(fig)
        
        st.subheader("Handling Missing Data")
        action = st.selectbox("Choose Action", ["None", "Drop Rows with Missing Values", "Fill with Mean"])
        if action == "Drop Rows with Missing Values":
            if st.button("Confirm Drop"):
                st.session_state.df = df.dropna()
                st.success("Rows with missing values dropped.")
        elif action == "Fill with Mean":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                if st.button("Confirm Fill"):
                    df_filled = df.copy()
                    for col in numeric_cols:
                        df_filled[col].fillna(df[col].mean(), inplace=True)
                    st.session_state.df = df_filled
                    st.success("Missing values filled with mean.")
            else:
                st.warning("No numeric columns to fill.")

# Download Report Section
elif menu == "Download Report":
    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state.df
        st.header("Download Summary Report")
        summary = df.describe()
        csv = summary.to_csv().encode('utf-8')
        st.download_button(
            label="Download Descriptive Statistics as CSV",
            data=csv,
            file_name='data_summary.csv',
            mime='text/csv'
        )

# About Section
elif menu == "About":
    st.header("About This Dashboard")
    st.write("""
    This dashboard allows you to upload CSV datasets, explore their structure, perform descriptive statistics, visualize data, handle missing values, and download reports.
    
    **Libraries Used:**
    - Streamlit for the interactive interface
    - Pandas for data manipulation
    - NumPy for numerical computations
    - Matplotlib and Seaborn for visualizations
    """)

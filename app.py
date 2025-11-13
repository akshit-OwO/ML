import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- Data Loading: Access the global df_numeric DataFrame ---
try:
    # Safely get the df_numeric variable from the notebook's global scope
    if 'df_numeric' in globals():
        df_numeric = globals()['df_numeric']
    else:
        st.error("Error: 'df_numeric' not found in the global scope. Run your cleaning script first!")
        st.stop()
except Exception as e:
    st.error(f"An error occurred while accessing the DataFrame: {e}")
    st.stop()

# Get the list of all numeric columns
column_options = sorted(list(df_numeric.columns))


# --- 1. Define the Core Correlation Function ---

def calculate_and_interpret(col_x, col_y, df):
    """Calculates correlation and returns interpretation text."""

    if col_x == col_y:
        return "Please select two different columns to see a meaningful relationship.", "red"

    # Calculate Pearson correlation (r)
    r = df[col_x].corr(df[col_y])

    # Interpretation logic
    if abs(r) >= 0.7:
        strength = "**Very Strong**"
    elif abs(r) >= 0.4:
        strength = "**Moderate to Strong**"
    elif abs(r) >= 0.2:
        strength = "**Weak to Moderate**"
    else:
        strength = "**Very Weak or No**"

    direction = "Positive" if r > 0 else "Negative" if r < 0 else "None"

    # Compile result text
    result_text = (
        f"**Pearson Correlation Coefficient (r):** `{r:.4f}`\n\n"
        f"**Interpretation:** {strength} {direction} linear relationship."
    )
    return result_text, "blue"


# --- 2. Build the Streamlit GUI ---

st.title("Correlation Explorer 🔎")
st.markdown(f"**Data Loaded:** {df_numeric.shape[0]} rows, {df_numeric.shape[1]} numeric columns.")
st.markdown("Select two features to instantly view their linear relationship.")

# --- Layout: Use columns for clean side-by-side selection ---
col1, col2 = st.columns(2)

with col1:
    feature_x = st.selectbox(
        label='Feature 1 (X-axis)',
        options=column_options,
        index=0,
        key='x_select'
    )

with col2:
    default_y_index = 1 if len(column_options) > 1 else 0
    
    feature_y = st.selectbox(
        label='Feature 2 (Y-axis)',
        options=column_options,
        index=default_y_index,
        key='y_select'
    )

st.markdown("---")

# --- 3. Display Results ---

if feature_x and feature_y:
    
    # Calculate interpretation text
    result_text, text_color = calculate_and_interpret(feature_x, feature_y, df_numeric)
    
    # Display the interpretation
    st.subheader("Correlation Result")
    st.info(result_text)

    # --- Plotting ---
    if feature_x != feature_y:
        st.subheader("Scatter Plot Visualization")
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.regplot(
            x=df_numeric[feature_x], 
            y=df_numeric[feature_y], 
            ax=ax,
            scatter_kws={'alpha': 0.1}, # Reduced transparency for large dataset
            line_kws={"color": "red"}
        )
        
        r_value = df_numeric[feature_x].corr(df_numeric[feature_y])
        ax.set_title(f'Scatter Plot: {feature_x} vs {feature_y} (r={r_value:.2f})')
        ax.set_xlabel(feature_x)
        ax.set_ylabel(feature_y)
        ax.grid(True, linestyle='--', alpha=0.6)
        
        st.pyplot(fig)

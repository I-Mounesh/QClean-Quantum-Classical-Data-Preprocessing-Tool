import streamlit as st
import cirq
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# --- Page Configuration ---
st.set_page_config(
    page_title="QClean",
    page_icon="⚛️",
    layout="wide"
)

# --- The Quantum Data Tool Class ---
class QuantumDataTool:
    def __init__(self, df):
        self.df = df.copy()
        self.raw_df = df.copy()
        self.qubits = []
        self.circuit = cirq.Circuit()

    def robust_clean(self):
        """Phase 1: Classical Preprocessing"""
        # 1. Inconsistency: Strip whitespace and Title Case strings
        self.df = self.df.apply(lambda x: x.str.strip().str.title() if x.dtype == "object" else x)

        # 2. Missing/Nulls: Median for numbers, 'Unknown' for text
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns

        if not num_cols.empty:
            self.df[num_cols] = SimpleImputer(strategy='median').fit_transform(self.df[num_cols])
        
        if not cat_cols.empty:
            self.df[cat_cols] = self.df[cat_cols].fillna("Unknown")

        # 3. Outliers: Capping using Interquartile Range (IQR)
        for col in num_cols:
            Q1, Q3 = self.df[col].quantile(0.25), self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            self.df[col] = np.clip(self.df[col], Q1 - 1.5*IQR, Q3 + 1.5*IQR)

        # 4. Encoding: Convert text categories to numbers
        for col in cat_cols:
            self.df[col] = LabelEncoder().fit_transform(self.df[col])

        return self.df

    def map_to_cirq(self, row_index=0):
        """Phase 2: Quantum Transformation (Angle Encoding)"""
        # Scale data to [0, pi] for Ry rotation gates
        scaler = MinMaxScaler(feature_range=(0, np.pi))
        scaled_data = scaler.fit_transform(self.df)

        if row_index >= len(scaled_data):
            return None

        data_row = scaled_data[row_index]
        num_features = len(data_row)

        # Initialize one qubit per feature
        self.qubits = [cirq.GridQubit(i, 0) for i in range(num_features)]
        self.circuit = cirq.Circuit()

        # Apply Ry rotations: theta = scaled feature value
        for i, val in enumerate(data_row):
            self.circuit.append(cirq.ry(val)(self.qubits[i]))

        # Add measurement to all qubits
        self.circuit.append(cirq.measure(*self.qubits, key='result'))

        return self.circuit

# --- Helper Function for Plots ---
def plot_stats(df, box_col):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Boxplot
    sns.boxplot(x=df[box_col], ax=axes[0], color='lightgreen')
    axes[0].set_title(f"Cleaned Distribution: {box_col}")

    # Correlation Heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1])
        axes[1].set_title("Quantum Feature Correlation")
    
    plt.tight_layout()
    return fig

# --- Main App Interface ---
st.title("⚛️ Quantum Data Preprocessing & Encoding")
st.markdown("Upload a CSV to clean it classically and transform it into a **Quantum Circuit**.")

# 1. Sidebar for Inputs
with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    shots = st.slider("Simulation Shots", 10, 1000, 100)
    st.divider()
    st.info("This tool uses **Angle Encoding** to map features to qubit rotation angles.")

# 2. Execution Logic
if uploaded_file is not None:
    # Initialize tool with the uploaded data
    df_input = pd.read_csv(uploaded_file)
    tool = QuantumDataTool(df_input)
    
    # Process Tabs
    tab1, tab2, tab3 = st.tabs(["🧹 Cleaning", "📊 Analysis", "🧩 Quantum Circuit"])

    # --- TAB 1: DATA CLEANING ---
    with tab1:
        st.subheader("Classical Data Preparation")
        
        # Perform robust cleaning
        clean_df = tool.robust_clean()
        
        # Prepare CSV for download (Fixed NameError by defining it here)
        csv_download = clean_df.to_csv(index=False).encode('utf-8')

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Raw Input Data (Preview)**")
            st.dataframe(df_input.head(10))
        
        with c2:
            st.write("**Cleaned & Encoded Data**")
            st.dataframe(clean_df.head(10))
            
            # THE DOWNLOAD BUTTON
            st.download_button(
                label="📥 Download QClean.csv",
                data=csv_download,
                file_name='QClean.csv',
                mime='text/csv',
                help="Click to download the preprocessed and encoded dataset."
            )

    # --- TAB 2: ANALYSIS ---
    with tab2:
        st.subheader("Statistical Stability")
        num_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
        
        if num_cols:
            selected_col = st.selectbox("Select column to inspect outliers:", num_cols)
            st.pyplot(plot_stats(clean_df, selected_col))
        else:
            st.error("No numeric columns available for analysis.")

    # --- TAB 3: QUANTUM CIRCUIT ---
    with tab3:
        st.subheader("Quantum State Transformation")
        
        row_idx = st.number_input("Select Row Index to encode", 0, len(clean_df)-1, 0)
        
        circuit = tool.map_to_cirq(row_index=row_idx)
        
        if circuit:
            col_a, col_b = st.columns([2, 1])
            
            with col_a:
                st.markdown("**Circuit Diagram**")
                st.code(circuit, language="text")
                st.caption("Each $R_y$ gate angle is derived from the normalized feature value of the selected row.")

            with col_b:
                st.markdown("**Simulation Result**")
                simulator = cirq.Simulator()
                result = simulator.run(circuit, repetitions=shots)
                counts = result.histogram(key='result')
                
                # Plotting the result
                hist_data = pd.DataFrame(list(counts.items()), columns=['State', 'Frequency'])
                st.bar_chart(hist_data.set_index('State'))
                st.write(f"Measured States (Shots: {shots})")

else:
    st.warning("Please upload a CSV file in the sidebar to start the quantum pipeline.")
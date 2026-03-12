"""
ARP MitM Detection - Streamlit UI
A web interface for demonstrating ARP Man-in-the-Middle attack detection using ML.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier

# Page config
st.set_page_config(
    page_title="ARP MitM Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
    }
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #1E88E5, #42A5F5);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(sample_size=None):
    """Load and prepare the dataset."""
    try:
        dfa = pd.read_csv("arp-MitM-network-flow-logs.csv")
        dfn = pd.read_csv("ARP_MitM_labels.csv")
    except FileNotFoundError as e:
        st.error(f"Data file not found. Make sure you're running from the project folder. {e}")
        return None, None, None

    dfa["y"] = 1  # Attack
    dfn["y"] = 0  # Normal

    df = pd.concat([dfa, dfn], ignore_index=True)

    # Optional sampling for faster demo
    if sample_size and sample_size < len(df):
        # Balance: take equal from each class if possible
        attack_idx = df[df["y"] == 1].index
        normal_idx = df[df["y"] == 0].index
        n_each = sample_size // 2
        sampled_attack = df.loc[attack_idx[:min(n_each, len(attack_idx))]]
        sampled_normal = df.loc[normal_idx[:min(n_each, len(normal_idx))]]
        df = pd.concat([sampled_attack, sampled_normal], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df, dfa, dfn


def preprocess_data(df):
    """Clean and encode the data."""
    df = df.copy()
    df.drop(columns=["Info", "No."], errors="ignore", inplace=True)
    drop_cols = [c for c in df.columns if "Unnamed" in str(c) or c == "x" or c == ""]
    df.drop(columns=drop_cols, errors="ignore", inplace=True)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.mean(numeric_only=True), inplace=True)

    for col in ["Source", "Destination", "Protocol"]:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    return df


def train_models(X_train, X_test, y_train, y_test):
    """Train Random Forest and XGBoost, return predictions and models."""
    # Random Forest
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred_rf = clf.predict(X_test)

    # XGBoost
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)

    return {
        "rf": {"model": clf, "pred": y_pred_rf},
        "xgb": {"model": xgb, "pred": y_pred_xgb}
    }


def main():
    # Header
    st.markdown('<p class="main-header">🛡️ ARP MitM Attack Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Machine Learning-based detection of ARP Man-in-the-Middle attacks using Random Forest & XGBoost</p>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("⚙️ Settings")
    st.sidebar.markdown("---")

    sample_option = st.sidebar.selectbox(
        "Data sample size (for faster demo)",
        ["Full dataset", "5,000 rows", "10,000 rows", "20,000 rows"],
        help="Smaller samples load and train faster"
    )
    sample_map = {"Full dataset": None, "5,000 rows": 5000, "10,000 rows": 10000, "20,000 rows": 20000}
    sample_size = sample_map[sample_option]

    model_choice = st.sidebar.multiselect(
        "Models to train",
        ["Random Forest", "XGBoost"],
        default=["Random Forest", "XGBoost"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📁 Data Files")
    st.sidebar.info("Requires:\n- arp-MitM-network-flow-logs.csv\n- ARP_MitM_labels.csv")

    # Load data
    with st.spinner("Loading data..."):
        df, dfa, dfn = load_data(sample_size)

    if df is None:
        st.stop()

    # Data overview
    st.markdown("## 📊 Data Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total samples", f"{len(df):,}")
    with col2:
        attack_count = (df["y"] == 1).sum()
        st.metric("Attack samples", f"{attack_count:,}")
    with col3:
        normal_count = (df["y"] == 0).sum()
        st.metric("Normal samples", f"{normal_count:,}")
    with col4:
        st.metric("Features", len(df.columns) - 1)

    with st.expander("View raw data preview"):
        st.dataframe(df.head(100), use_container_width=True)

    # Train models
    st.markdown("## 🤖 Model Training")
    if st.button("▶️ Train Models", type="primary", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()

        status.text("Preprocessing data...")
        progress.progress(20)
        df_clean = preprocess_data(df)

        X = df_clean.drop(columns=["y"])
        y = df_clean["y"]

        # Handle case where y might have only one class
        if len(y.unique()) < 2:
            st.error("Dataset has only one class. Need both Attack and Normal samples.")
            st.stop()

        status.text("Scaling features...")
        progress.progress(40)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        status.text("Splitting train/test...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        status.text("Training models...")
        progress.progress(60)
        results = train_models(X_train, X_test, y_train, y_test)

        progress.progress(90)
        status.text("Generating results...")

        # Store in session state
        st.session_state["results"] = results
        st.session_state["y_test"] = y_test
        st.session_state["df"] = df
        st.session_state["trained"] = True

        progress.progress(100)
        status.text("Done!")
        st.success("Models trained successfully!")
        st.rerun()

    # Display results
    if st.session_state.get("trained", False):
        results = st.session_state["results"]
        y_test = st.session_state["y_test"]
        df = st.session_state["df"]

        st.markdown("## 📈 Results")

        # Metrics in columns
        rf_pred = results["rf"]["pred"]
        xgb_pred = results["xgb"]["pred"]

        col1, col2 = st.columns(2)

        with col1:
            if "Random Forest" in model_choice:
                st.markdown("### Random Forest")
                rf_acc = accuracy_score(y_test, rf_pred) * 100
                st.metric("Accuracy", f"{rf_acc:.2f}%")
                st.code(classification_report(y_test, rf_pred, target_names=["Normal", "Attack"]))

        with col2:
            if "XGBoost" in model_choice:
                st.markdown("### XGBoost")
                xgb_acc = accuracy_score(y_test, xgb_pred) * 100
                st.metric("Accuracy", f"{xgb_acc:.2f}%")
                st.code(classification_report(y_test, xgb_pred, target_names=["Normal", "Attack"]))

        # Visualizations
        st.markdown("## 📉 Visualizations")

        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            st.markdown("#### Confusion Matrix (XGBoost)")
            cm = confusion_matrix(y_test, xgb_pred)
            fig1, ax1 = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Normal", "Attack"],
                        yticklabels=["Normal", "Attack"], ax=ax1)
            ax1.set_xlabel("Predicted")
            ax1.set_ylabel("Actual")
            ax1.set_title("MITM Detection - Confusion Matrix")
            st.pyplot(fig1)
            plt.close()

        with viz_col2:
            st.markdown("#### Attack vs Normal Distribution")
            counts = df["y"].value_counts()
            labels = ["Normal", "Attack"]
            sizes = [counts.get(0, 0), counts.get(1, 0)]
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90, colors=["#42A5F5", "#EF5350"])
            ax2.set_title("Traffic Distribution")
            ax2.axis("equal")
            st.pyplot(fig2)
            plt.close()

        # Algorithm comparison
        st.markdown("#### Algorithm Accuracy Comparison")
        algorithms = []
        accuracies = []
        if "Random Forest" in model_choice:
            algorithms.append("Random Forest")
            accuracies.append(accuracy_score(y_test, rf_pred) * 100)
        if "XGBoost" in model_choice:
            algorithms.append("XGBoost")
            accuracies.append(accuracy_score(y_test, xgb_pred) * 100)

        if algorithms:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            bars = ax3.bar(algorithms, accuracies, color=["#1E88E5", "#43A047"])
            ax3.set_ylim(0, 100)
            ax3.set_ylabel("Accuracy (%)")
            ax3.set_title("Model Comparison")
            for bar in bars:
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f"{bar.get_height():.1f}%", ha="center", fontsize=11)
            st.pyplot(fig3)
            plt.close()

    # Footer
    st.markdown("---")
    st.caption("ARP MitM Detection Demo | Built with Streamlit, scikit-learn & XGBoost")


if __name__ == "__main__":
    main()

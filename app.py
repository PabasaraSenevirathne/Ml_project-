# app.py
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px

ROOT = Path(__file__).parent

@st.cache_data
def load_dataset(path=ROOT / "data" / "dataset.csv"):
    return pd.read_csv(path)

@st.cache_resource
def load_artifact(path=ROOT / "model.pkl"):
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"❌ Could not load model artifact: {e}")
        return None

def main():
    st.set_page_config(page_title="🩺 Diabetes Prediction", layout="wide")
    st.title("🩺 Diabetes Prediction (Pima Indians dataset)")
    st.write("A simple Streamlit app that loads a trained pipeline and predicts diabetes outcome.")

    artifact = load_artifact()
    df = load_dataset()

    # Use dictionary: key = internal value, value = label shown in UI
    menu_options = {
        "home": "🏠 Home / Data",
        "visualize": "📊 Visualize",
        "predict": "🤖 Predict",
        "performance": "📈 Model Performance",
        "about": "ℹ️ About"
    }

    choice_label = st.sidebar.selectbox("📂 Page", list(menu_options.values()))
    choice = [k for k, v in menu_options.items() if v == choice_label][0]  # get key from label

    if choice == "home":
        st.header("📄 Dataset Overview")
        st.write(f"**📏 Shape:** {df.shape}")
        st.dataframe(df.head(100))
        st.markdown("**🗂 Columns:** " + ", ".join(df.columns.tolist()))

    elif choice == "visualize":
        st.header("📊 Visualizations")
        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        col = st.selectbox("📌 Select column for histogram", numeric_cols,
                           index=numeric_cols.index("Glucose") if "Glucose" in numeric_cols else 0)
        fig = px.histogram(df, x=col, nbins=30, title=f"📉 Histogram of {col}")
        st.plotly_chart(fig, use_container_width=True)

        if len(numeric_cols) >= 2:
            xcol = st.selectbox("📌 X-axis", numeric_cols, index=0)
            ycol = st.selectbox("📌 Y-axis", numeric_cols, index=1)
            fig2 = px.scatter(df, x=xcol, y=ycol, color="Outcome", title="🔍 Scatter Plot")
            st.plotly_chart(fig2, use_container_width=True)

    elif choice == "predict":
        st.header("🤖 Make a Prediction")
        if artifact is None:
            st.warning("⚠️ Model artifact not found — run the training notebook and ensure model.pkl exists at project root.")
            return

        feat_names = artifact['feature_names']
        defaults = artifact.get('default_input', {})
        st.write("✏️ Enter values or use the defaults (medians from training set).")

        input_data = {}
        cols = st.columns(4)
        for i, f in enumerate(feat_names):
            default_val = float(defaults.get(f, 0.0))
            with cols[i % 4]:
                input_data[f] = st.number_input(f, value=default_val, format="%.4f")

        if st.button("🚀 Predict"):
            inp_df = pd.DataFrame([input_data], columns=feat_names)
            try:
                pipeline = artifact['pipeline']
                pred = pipeline.predict(inp_df)[0]
                st.markdown(f"### 🎯 Prediction: **{'🩸 Diabetic (1)' if pred==1 else '✅ Non-diabetic (0)'}**")
                if hasattr(pipeline, "predict_proba"):
                    proba = pipeline.predict_proba(inp_df)[0]
                    st.write("📊 Probability (class 0, class 1):", [float(p) for p in proba])
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")

    elif choice == "performance":
        st.header("📈 Model Performance (saved metrics)")
        if artifact is None:
            st.warning("⚠️ No artifact loaded.")
        else:
            metrics = artifact.get('metrics', {})
            st.write(metrics)

    elif choice == "about":
        st.header("ℹ️ About This App")
        st.markdown("""
        - 📂 **Dataset:** Pima Indians Diabetes Dataset.
        - 🎯 **Target column:** Outcome (0 = non-diabetic, 1 = diabetic).
        - 🛠 **Model:** RandomForest (best from GridSearch) saved as a scikit-learn pipeline in model.pkl.
        - 🔄 **To retrain:** open `notebooks/model_training.ipynb`, run all cells, and re-run the app.
        """)

if __name__ == "__main__":
    main()

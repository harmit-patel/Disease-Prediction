import streamlit as st
import numpy as np
import joblib

# ================================
# Load saved objects
# ================================
MODEL_FILE = "disease_model.pkl"
ENCODER_FILE = "label_encoder.pkl"
SYMPTOMS_FILE = "symptom_cols.pkl"

model = joblib.load(MODEL_FILE)
label_encoder = joblib.load(ENCODER_FILE)
symptom_cols = joblib.load(SYMPTOMS_FILE)

# ================================
# Streamlit page config
# ================================
st.set_page_config(
    page_title="Disease Prediction",
    page_icon="🩺",
    layout="wide",
)

# ================================
# Sidebar
# ================================
with st.sidebar:
    st.title("🩺 Disease Predictor")
    st.markdown(
        """
        **About this app**

        - Dataset: *Disease Prediction Using Machine Learning* (kaushil268)  
        - Trained on 132 symptoms → 42 diseases  
        - Backend model: ensemble classifier (e.g., Stacking / Random Forest)  
        - This tool is for **educational/demo purposes only** and **not** a medical device.
        """
    )
    st.markdown("---")
    st.markdown("Created as part of a Machine Learning project.")

# ================================
# Main layout
# ================================
st.title("Symptom-based Disease Prediction")

st.markdown(
    "Select all symptoms that apply to you from the list below, "
    "choose a model (if multiple are available), and click **Predict**."
)

# If you later save multiple models, you can expose them here.
# For now, we only have one deployed model name.
available_models = {
    "Deployed Model (Ensemble)": model,
}

col_left, col_mid, col_right = st.columns([1.2, 2.5, 1.3])

# --------------------------------
# Left column: model choice + button
# --------------------------------
with col_left:
    st.subheader("Model Selection")
    chosen_model_name = st.selectbox(
        "Select model to use:",
        list(available_models.keys()),
        index=0,
    )
    chosen_model = available_models[chosen_model_name]

    st.markdown("### Actions")
    predict_button = st.button("🔍 Predict Disease", type="primary")

# --------------------------------
# Middle column: symptom checkboxes
# --------------------------------
with col_mid:
    st.subheader("Select Your Symptoms")

    st.markdown(
        "Tick the checkboxes for all symptoms you currently have. "
        "Symptoms are grouped in columns for easier scanning."
    )

    # Show symptoms in 3 columns of checkboxes
    n_cols = 3
    cols = st.columns(n_cols)
    symptom_flags = [False] * len(symptom_cols)

    for i, symptom in enumerate(symptom_cols):
        col_index = i % n_cols
        with cols[col_index]:
            symptom_flags[i] = st.checkbox(symptom.replace("_", " ").title(), key=f"sym_{i}")

    # Collect selected symptom names
    selected_symptoms = [
        symptom_cols[i] for i, flag in enumerate(symptom_flags) if flag
    ]

# --------------------------------
# Right column: prediction output
# --------------------------------
with col_right:
    st.subheader("Prediction Result")

    if predict_button:
        if not selected_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            # Build feature vector
            x = np.zeros(len(symptom_cols))
            for s in selected_symptoms:
                if s in symptom_cols:
                    idx = symptom_cols.index(s)
                    x[idx] = 1
            x = x.reshape(1, -1)

            # Predict
            y_pred_enc = chosen_model.predict(x)[0]
            disease = label_encoder.inverse_transform([y_pred_enc])[0]

            st.success("Prediction complete ✅")
            st.markdown(f"### 🧾 Predicted Disease:\n**{disease}**")
            st.markdown(f"**Model used:** {chosen_model_name}")

            with st.expander("View selected symptoms"):
                st.write(", ".join(selected_symptoms))
    else:
        st.info("Select your symptoms and click **Predict Disease** to see the result.")

import streamlit as st
from PIL import Image
from app_model import load_or_create_mock_model, predict_crop_disease

st.set_page_config(
    page_title="AgroInsight | AI Crop Diagnostics",
    page_icon="🌱",
    layout="wide"
)

model, is_mock = load_or_create_mock_model()

# Sidebar Metadata Panels
with st.sidebar:
    st.markdown("<h2 style='color: #2E7D32;'>🌱 AgroInsight AI</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### System Architecture")
    if is_mock:
        st.warning("⚠️ Running on Mock Weights. Complete training to activate.")
    else:
        st.success("⚡ Model Pipeline Active")
    st.info("Architecture: MobileNetV3\n\nInput Dimension: 224x224x3\n\nTarget Classes: 38 Categories")

# Main Interface
st.markdown("# 🌾 AI Crop Health & Disease Diagnostic System")
st.markdown("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📷 Leaf Specimen Upload")
    uploaded_file = st.file_uploader("Drop image file here...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Sample Matrix", use_container_width=True)
        analyze_btn = st.button("Run Diagnostic Analysis")

with col2:
    st.markdown("### 📊 Diagnostic Intelligence Report")
    
    if uploaded_file is not None and 'analyze_btn' in locals() and analyze_btn:
        with st.spinner("Processing image matrix..."):
            predicted_label, confidence_score = predict_crop_disease(image, model)
            
            parts = predicted_label.split("___")
            crop = parts[0].replace("_", " ").title()
            condition = parts[1].replace("_", " ").title() if len(parts) > 1 else "Unknown Matrix"
            
            # Safe Native Streamlit Interface Components
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(label="🌿 Identified Crop Target", value=crop)
            with m_col2:
                st.metric(label="🔍 Diagnostic Evaluation", value=condition)
                
            st.markdown("---")
            st.metric(label="📈 Model Prediction Confidence Score", value=f"{confidence_score:.2f}%")
            
            if "healthy" not in condition.lower():
                st.error(f"⚠️ **Treatment Recommended:** Isolate affected vectors immediately. Check local humidity and apply appropriate treatment for **{condition}**.")
            else:
                st.balloons()
                st.success("Specimen matches healthy benchmarks.")
    else:
        st.info("Awaiting image upload to run diagnostics.")
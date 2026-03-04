import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Page configuration
st.set_page_config(page_title="KNN Disease Predictor", layout="wide")
st.title("🎯 KNN Disease Prediction System")

st.markdown(
    "This application uses a K-Nearest Neighbors classifier "
    "to predict disease outcomes based on health metrics. "
    "Enter your health parameters and click 'Predict Outcome' to get results."
)

# Initialize or load dataset
@st.cache_resource
def load_and_train_model():
    """Load or create dataset and train KNN model"""
    try:
        # Try to load diabetes dataset
        dataset = pd.read_csv("diabetes.csv")
    except FileNotFoundError:
        # Generate synthetic dataset if file not found
        np.random.seed(42)
        n_samples = 768
        dataset = pd.DataFrame({
            'Pregnancies': np.random.randint(0, 17, n_samples),
            'Glucose': np.random.randint(44, 200, n_samples),
            'BloodPressure': np.random.randint(24, 122, n_samples),
            'SkinThickness': np.random.randint(7, 99, n_samples),
            'Insulin': np.random.randint(14, 846, n_samples),
            'BMI': np.random.uniform(18.2, 67.1, n_samples),
            'DiabetesPedigreeFunction': np.random.uniform(0.078, 2.42, n_samples),
            'Age': np.random.randint(21, 81, n_samples),
            'Outcome': np.random.randint(0, 2, n_samples)
        })
    
    # Prepare features and target
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train KNN model
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_scaled, y)
    
    return model, scaler, dataset.columns[:-1].tolist()

# Load model and scaler
model, scaler, feature_names = load_and_train_model()

# Input section
st.header("📋 Enter Your Health Parameters")

inputs = {}
feature_labels = {
    'Pregnancies': 'Number of Pregnancies',
    'Glucose': 'Glucose Level (mg/dL)',
    'BloodPressure': 'Blood Pressure (mmHg)',
    'SkinThickness': 'Skin Thickness (mm)',
    'Insulin': 'Insulin Level (mIU/L)',
    'BMI': 'Body Mass Index (BMI)',
    'DiabetesPedigreeFunction': 'Diabetes Pedigree Function',
    'Age': 'Age (years)'
}

# Create input fields in a grid layout
cols = st.columns(2)
for idx, feature in enumerate(feature_names):
    col = cols[idx % 2]
    with col:
        label = feature_labels[feature]
        
        # Use number input boxes without limits
        if feature == 'DiabetesPedigreeFunction':
            inputs[feature] = st.number_input(
                label,
                value=0.5,
                step=0.01
            )
        elif feature == 'BMI':
            inputs[feature] = st.number_input(
                label,
                value=25.0,
                step=0.1
            )
        else:
            inputs[feature] = st.number_input(
                label,
                value=0,
                step=1
            )

# Create prediction section
st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    predict_button = st.button("🔮 Predict Outcome", use_container_width=True, type="primary")

# Make prediction
if predict_button:
    # Create input array in correct feature order
    input_array = np.array([[inputs[feature] for feature in feature_names]])
    
    # Scale the input
    input_scaled = scaler.transform(input_array)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    # Display results
    st.divider()
    
    # Determine chance level based on probability
    disease_prob = prediction_proba[1]  # Probability of disease (outcome=1)
    
    if disease_prob >= 0.7:
        chance_level = "HIGH CHANCE"
        color = "#ff4444"
        emoji = "⚠️"
        message = "There is a high chance of disease. Please consult with a healthcare professional immediately."
    elif disease_prob >= 0.4:
        chance_level = "MEDIUM CHANCE"
        color = "#ffaa00"
        emoji = "⚡"
        message = "There is a moderate chance of disease. Monitor your health and consult with a healthcare professional."
    elif disease_prob > 0:
        chance_level = "LOW CHANCE"
        color = "#00aa55"
        emoji = "✅"
        message = "There is a low chance of disease. Keep up with healthy habits!"
    else:
        chance_level = "NO CHANCE"
        color = "#00aa55"
        emoji = "✅"
        message = "No indication of disease. Keep up with healthy habits!"
    
    # Result container
    st.markdown(
        f"""
        <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center;">
            <h2 style="color: white; margin: 0;">{emoji} {chance_level}</h2>
            <p style="color: white; font-size: 16px; margin: 10px 0 0 0;">
                {message}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    # Display prediction confidence
    st.subheader("📊 Chance Analysis")
    confidence_col1, confidence_col2 = st.columns(2)
    with confidence_col1:
        st.metric("No Disease Probability", f"{prediction_proba[0]:.2%}")
    with confidence_col2:
        st.metric("Disease Probability", f"{prediction_proba[1]:.2%}")



import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# --- 1. APP HEADER ---
st.set_page_config(page_title="Sales Predictor", page_icon="📈")
st.title("📈 Advertising Sales Predictor")
st.write("Welcome to the Marketing Dashboard! Adjust the sliders on the left to allocate your advertising budget and see the predicted sales instantly.")

# --- 2. LOAD DATA & TRAIN MODEL ---
# We use @st.cache_data so the data only loads once, keeping the app fast!
@st.cache_data
def train_model():
    # Load the data
    df = pd.read_csv("data/Advertising.csv")
    
    # Drop the index column if it exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
        
    # Separate features and target
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    # Train the model
    model = LinearRegression()
    model.fit(X, y)
    return model

# Initialize the model
model = train_model()

# --- 3. USER INTERFACE (SIDEBAR SLIDERS) ---
st.sidebar.header("💰 Set Ad Budget")
st.sidebar.write("Slide to adjust your spending (in thousands):")

# Create interactive sliders (min value, max value, default starting value)
tv_spend = st.sidebar.slider("TV Budget", 0.0, 300.0, 150.0)
radio_spend = st.sidebar.slider("Radio Budget", 0.0, 50.0, 25.0)
newspaper_spend = st.sidebar.slider("Newspaper Budget", 0.0, 100.0, 50.0)

# --- 4. PREDICTION LOGIC ---
# Package the user's slider inputs into a format the model understands
user_input = pd.DataFrame({
    'TV': [tv_spend],
    'Radio': [radio_spend],
    'Newspaper': [newspaper_spend]
})

# Make the prediction
prediction = model.predict(user_input)

# --- 5. DISPLAY RESULTS ---
st.write("---")
st.subheader("🎯 Predicted Sales")

# Display the result in a nice, large green box
st.success(f"**{prediction[0]:.2f} Units**")

# Add the business insights we discovered earlier
st.info("""
**💡 Data Insights from our ML Model:**
* **Radio** provides the highest return on investment. 
* **TV** provides a steady, reliable return.
* **Newspaper** spending has almost zero impact on total sales.
""")
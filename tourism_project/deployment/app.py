import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI
st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This application predicts whether a customer is likely to purchase the **Wellness Tourism Package**.
Enter the customer and interaction details below to get a prediction.
""")

# Customer details
age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
gender = st.selectbox("Gender", ["Female", "Male"])
marital_status = st.selectbox("Marital Status", ["Married", "Divorced", "Unmarried", "Single"])
occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income = st.number_input("Monthly Income", min_value=0, max_value=200000, value=22000, step=500)
city_tier = st.selectbox("City Tier", [1, 2, 3])
passport = st.selectbox("Has Passport", ["No", "Yes"])
own_car = st.selectbox("Owns a Car", ["No", "Yes"])
trips = st.number_input("Number of Trips per Year", min_value=0, max_value=30, value=3, step=1)
persons = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
children = st.number_input("Number of Children Visiting (below 5 years)", min_value=0, max_value=5, value=1, step=1)
property_star = st.selectbox("Preferred Property Star", [3, 4, 5])

# Interaction details
type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
duration = st.number_input("Duration of Pitch (minutes)", min_value=0, max_value=150, value=15, step=1)
followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=4, step=1)
satisfaction = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5], index=2)

# Assemble input into DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

# Predict button
if st.button("Predict Purchase"):
    probability = model.predict_proba(input_data)[0, 1]
    # same threshold as used for evaluation in train.py
    result = "Likely to Purchase" if probability >= 0.45 else "Unlikely to Purchase"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}** (probability {probability:.1%})")

import streamlit as st
import pickle
import numpy as np

# Load the saved model
@st.cache_resource
def load_model():
    with open('iris_decision_tree_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

# Load the saved scaler
@st.cache_resource
def load_scaler():
    with open('iris_scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    return scaler

model = load_model()
scaler = load_scaler()

st.title("Iris Species Prediction App")

# User inputs
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

# Prepare input data as array
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Scale input data using loaded scaler
input_data_scaled = scaler.transform(input_data)

# Predict button
if st.button("Predict"):
    prediction = model.predict(input_data_scaled)
    species_dict = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    st.success(f"Predicted Species: {species_dict[prediction[0]]}")
    ## also vosualize the descion tree using sns and matplotlib
    st.subheader("Decision Tree Visualization")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    plt.figure(figsize=(12, 8))
    plot_tree(model, filled=True, feature_names=["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"], class_names=["Setosa", "Versicolor", "Virginica"])
    st.pyplot(plt)
    st.write("This visualization shows how the decision tree makes predictions based on the input features.")
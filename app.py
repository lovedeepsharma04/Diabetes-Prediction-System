import os
import gradio as gr
import joblib

deployed_dt = joblib.load('diabetes_model.pkl')

def predict_diabetes(
    pregnancies, 
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree_function,
    age):
    input_data = [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree_function, age]]
    prediction = deployed_dt.predict(input_data)
    if prediction[0] == 1:
        return "Diabetic"
    else:
        return "Non-Diabetic"

interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies (Number of times pregnant)"),
        gr.Number(label="Glucose (Plasma glucose concentration)"),
        gr.Number(label="Blood Pressure (Diastolic blood pressure)"),
        gr.Number(label="Skin Thickness (Triceps skin fold thickness)"),
        gr.Number(label="Insulin (2-Hour serum insulin)"),
        gr.Number(label="BMI (Body mass index)"),
        gr.Number(label="Diabetes Pedigree Function (Genetic risk)"),
        gr.Number(label="Age (Years)")
    ],
    outputs=gr.Text(label="Assessment Result"),
    title="Diabetes Prediction System",
    description="Enter the medical metrics to predict diabetes risk using a K-Nearest Neighbors model."
)

if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
         server_port= 7860
    )
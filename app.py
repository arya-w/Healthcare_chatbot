from flask import Flask, request, render_template, jsonify
import pickle
import json
import random
import numpy as np
import pandas as pd

app = Flask(__name__)

# -----------------------------
# LOAD CHATBOT MODEL
# -----------------------------
with open("chatbot_model.pkl", "rb") as f:
    chatbot_data = pickle.load(f)

chatbot_model = chatbot_data["model"]
vectorizer = chatbot_data["vectorizer"]
id_to_tag = chatbot_data["id_to_tag"]

# Load intents
with open("intents.json") as f:
    intents = json.load(f)["intents"]

# -----------------------------
# LOAD HEALTH DIAGNOSIS MODEL
# -----------------------------
with open("health_model.pkl", "rb") as f:
    health_model = pickle.load(f)


# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# CHATBOT TEXT RESPONSE
# -----------------------------
def get_chatbot_response(message):
    X = vectorizer.transform([message])
    pred_id = chatbot_model.predict(X)[0]
    tag = id_to_tag[pred_id]

    for intent in intents:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand that."


@app.route("/chatbot", methods=["POST"])
def chatbot():
    data = request.json
    user_msg = data.get("message", "")

    if not user_msg:
        return {"response": "Please type something."}

    bot_reply = get_chatbot_response(user_msg)
    return {"response": bot_reply}


# -----------------------------
# SYMPTOM → FEATURE CONVERSION
# -----------------------------
def convert_symptoms_to_features(symptoms_text):
    features = {
        "Fever": "no",
        "Cough": "no",
        "Fatigue": "no",
        "Difficulty Breathing": "no"
    }

    # Fever
    if "fever" in symptoms_text:
        features["Fever"] = "yes"

    # Cough / Cold
    if "cough" in symptoms_text or "cold" in symptoms_text or "sneeze" in symptoms_text:
        features["Cough"] = "yes"

    # Fatigue
    if ("fatigue" in symptoms_text or "tired" in symptoms_text or 
        "weak" in symptoms_text or "body pain" in symptoms_text or "ache" in symptoms_text):
        features["Fatigue"] = "yes"

    # Breathing problems
    if ("breath" in symptoms_text or "breathing" in symptoms_text or 
        "difficulty" in symptoms_text or "chest tight" in symptoms_text):
        features["Difficulty Breathing"] = "yes"

    # Rashes mapped to fatigue (viral infection indicator)
    if ("rash" in symptoms_text or "skin" in symptoms_text or "itch" in symptoms_text):
        features["Fatigue"] = "yes"

    return features


# -----------------------------
# DISEASE PREDICTION
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        symptoms_text = request.form.get("symptoms", "").lower()

        # Extract additional required fields
        age = float(request.form.get("age", 25))
        gender = request.form.get("gender", "female").lower()
        bp = request.form.get("bp", 120)
        cholesterol = request.form.get("cholesterol", 180)

        # Convert symptoms → model features
        features = convert_symptoms_to_features(symptoms_text)

        # Build dataframe exactly matching training model columns
        input_df = pd.DataFrame([{
            "Fever": features["Fever"],
            "Cough": features["Cough"],
            "Fatigue": features["Fatigue"],
            "Difficulty Breathing": features["Difficulty Breathing"],
            "Age": age,
            "Gender": gender,
            "Blood Pressure": bp,
            "Cholesterol Level": cholesterol
        }])

        # Predict
        prediction = health_model.predict(input_df)[0]

        return jsonify({"response": f"Possible condition: {prediction}"})

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"})


# -----------------------------
# RUN APP
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)

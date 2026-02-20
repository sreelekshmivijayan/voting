from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("eurovision_model.pkl")
model_columns = joblib.load("model_columns.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    
    input_data = {
        "Song.In.English": request.form["Song.In.English"],
        "Group.Solo": request.form["Group.Solo"],
        "danceability": float(request.form["danceability"]),
        "energy": float(request.form["energy"])
    }
    
    df_input = pd.DataFrame([input_data])
    
    # One-hot encode
    df_input = pd.get_dummies(df_input)
    df_input = df_input.reindex(columns=model_columns, fill_value=0)
    
    prediction = model.predict(df_input)[0]
    
    return f"Predicted Eurovision Points: {round(prediction,2)}"

@app.route("/voting_history", methods=["POST"])
def voting_history():
    
    country = request.form["country"]
    
    voting_df = pd.read_csv("Voting Final.csv")
    
    result = (
        voting_df[voting_df["Country"] == country]
        .groupby("Giver")["Points"]
        .sum()
        .sort_values(ascending=False)
        .idxmax()
    )
    
    return f"{country}'s historical best voting friend is: {result}"

if __name__ == "__main__":
    app.run(debug=True)
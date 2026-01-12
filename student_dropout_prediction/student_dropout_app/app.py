from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("dropout_model.pkl", "rb"))

features = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "health",
    "goout",
    "freetime"
]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        values = [
            int(request.form[f]) for f in features
        ]
        data = pd.DataFrame([values], columns=features)
        prediction = model.predict(data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

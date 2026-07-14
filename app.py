from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    email = request.form["email"]

    email = vectorizer.transform([email])

    prediction = model.predict(email)

    if prediction[0] == 1:
        result = "Spam"
    else:
        result = "Not Spam"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form["name"]

    result = model.predict([name])[0]

    return render_template(
        "result.html",
        name=name,
        prediction=result
    )

if __name__ == "__main__":
    app.run(debug=True)
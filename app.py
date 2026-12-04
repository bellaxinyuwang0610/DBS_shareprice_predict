from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("DBS_SGD_2.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    q = float(request.form.get("q"))
    pred = model.predict(pd.DataFrame({"SGD": [q]}))
    r = round(float(pred[0][0]), 2)
    return render_template("prediction.html", r=r, q=q)

if __name__ == "__main__":
    app.run()

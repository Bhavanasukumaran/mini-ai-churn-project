from flask import Flask, request, render_template
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.form.to_dict()
        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]

        if prediction == 1:
            result = "Customer is likely to CHURN ❌"
        else:
            result = "Customer is likely to STAY ✅"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=str(e))

if __name__ == "__main__":
    app.run(debug=True)
import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knnmodel.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name: (label, min, max, step, example)
NUMBERS = {
    "Age": ("Age (years)", 18, 100, 1, 54),
    "RestingBP": ("Resting blood pressure (mm Hg)", 50, 250, 1, 130),
    "Cholesterol": ("Cholesterol (mg/dL)", 50, 650, 1, 220),
    "MaxHR": ("Maximum heart rate", 60, 220, 1, 140),
    "Oldpeak": ("Oldpeak (ST depression)", -3, 7, 0.1, 1.0),
}

# name: (label, [(code, text)]); codes follow the model's label encoding
CHOICES = {
    "Sex": ("Sex", [(1, "Male"), (0, "Female")]),
    "ChestPainType": ("Chest pain type", [(0, "Asymptomatic"), (1, "Atypical angina"),
                                          (2, "Non-anginal pain"), (3, "Typical angina")]),
    "FastingBS": ("Fasting blood sugar above 120 mg/dL", [(0, "No"), (1, "Yes")]),
    "RestingECG": ("Resting ECG", [(1, "Normal"), (0, "LV hypertrophy"), (2, "ST-T abnormality")]),
    "ExerciseAngina": ("Chest pain during exercise", [(0, "No"), (1, "Yes")]),
    "ST_Slope": ("ST slope", [(2, "Up"), (1, "Flat"), (0, "Down")]),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart disease risk check</title>
<link href="https://fonts.googleapis.com/css2?family=Lexend:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --ink:#12343b; --bg:#eaf3f2; --card:#fff; --accent:#c8324a; --safe:#1f7a5a; --line:#bcd3d1; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Lexend,system-ui,sans-serif; background:var(--bg); color:var(--ink); }
  header { background:var(--ink); color:#fff; padding:32px 20px 72px; }
  header div, main { max-width:760px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:1.9rem; }
  header p { margin:0; color:#cfe4e2; }
  svg { display:block; width:100%; height:36px; margin-top:12px; }
  main { margin-top:-48px; padding:0 16px 32px; }
  form, .result { background:var(--card); border-radius:12px; padding:24px; border:1px solid var(--line); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:18px; }
  label { display:flex; flex-direction:column; justify-content:flex-end; gap:6px; font-size:.9rem; }
  input, select { font:inherit; color:var(--ink); background:#fff; padding:10px; border:1px solid var(--line); border-radius:6px; }
  :focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
  button { margin-top:24px; width:100%; padding:14px; font:600 1rem Lexend,sans-serif; color:#fff;
           background:var(--accent); border:0; border-radius:6px; cursor:pointer; }
  .result { margin-bottom:16px; border-left:8px solid var(--safe); }
  .result.high { border-left-color:var(--accent); }
  .result h2 { margin:0 0 6px; }
  small { display:block; margin-top:16px; }
</style>
</head>
<body>
<header><div>
  <h1>Heart disease risk check</h1>
  <p>Enter the patient's readings to get the model's prediction.</p>
  <svg viewBox="0 0 700 36" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 22H250l14-8 12 8h24l10 12 14-32 14 26 10-6h40l18-8 18 8H700" fill="none" stroke="#ff7a8c" stroke-width="2"/>
  </svg>
</div></header>
<main>
  {% if error %}<div class="result high" role="alert">{{ error }}</div>{% endif %}
  {% if result %}
  <div class="result {{ 'high' if result.high else '' }}" role="status">
    <h2>{{ 'Heart disease likely' if result.high else 'Heart disease unlikely' }}</h2>
    <div>{{ result.votes }}% of the nearest matching records had heart disease.</div>
  </div>
  {% endif %}
  <form method="post">
    <div class="grid">
      {% for name, (label, lo, hi, step, example) in numbers.items() %}
      <label>{{ label }}
        <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
               value="{{ values.get(name, example) }}" required>
      </label>
      {% endfor %}
      {% for name, (label, options) in choices.items() %}
      <label>{{ label }}
        <select name="{{ name }}">
          {% for code, text in options %}
          <option value="{{ code }}" {{ 'selected' if values.get(name) == code|string }}>{{ text }}</option>
          {% endfor %}
        </select>
      </label>
      {% endfor %}
    </div>
    <button type="submit">Predict risk</button>
    <small>For learning purposes only. This is not a medical diagnosis.</small>
  </form>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    values = request.form
    if request.method == "POST":
        try:
            row = {}
            for name, (label, lo, hi, _, _) in NUMBERS.items():
                row[name] = float(values[name])
                if not lo <= row[name] <= hi:
                    raise ValueError
            for name, (_, options) in CHOICES.items():
                row[name] = int(values[name])
                if row[name] not in [code for code, _ in options]:
                    raise ValueError
            X = pd.DataFrame([row])[list(model.feature_names_in_)]
            result = {
                "high": int(model.predict(X)[0]) == 1,
                "votes": round(model.predict_proba(X)[0][1] * 100),
            }
        except (KeyError, ValueError):
            error = "Check your entries. Each value must be within the allowed range."
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES,
                                  values=values, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

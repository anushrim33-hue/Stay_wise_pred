"""
StayWise — single-file Flask web app
Hospital Length-of-Stay (LOS) prediction with bed-capacity planning.

End-to-end: generates data -> cleans it -> trains & compares models -> serves
a web UI for:
  1. Single-patient LOS prediction with confidence range + risk tier
  2. Ward-level bed-capacity simulation for a batch of patients

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

FEATURES = ["age", "severity_score", "prior_admissions", "comorbidities"]

# ---------------------------------------------------------------------------
# STEP 1: Generate a synthetic hospital length-of-stay dataset.
# Replace with a real dataset by editing train_all() below.
# ---------------------------------------------------------------------------
def generate_dataset(n=600, seed=42):
    rng = np.random.default_rng(seed)

    age = rng.integers(1, 95, n)
    severity_score = rng.integers(1, 11, n)          # 1 (mild) - 10 (critical)
    prior_admissions = rng.integers(0, 8, n)
    comorbidities = rng.integers(0, 6, n)

    noise = rng.normal(0, 1.2, n)

    los = (
        1.0
        + 0.04 * age
        + 1.3 * severity_score
        + 0.8 * prior_admissions
        + 0.9 * comorbidities
        + noise
    )
    los = np.clip(los, 0.5, None)

    df = pd.DataFrame({
        "age": age,
        "severity_score": severity_score,
        "prior_admissions": prior_admissions,
        "comorbidities": comorbidities,
        "length_of_stay": los.round(1),
    })

    # inject a few dirty/implausible rows (data-entry errors)
    idx = rng.choice(df.index, 8, replace=False)
    df.loc[idx[:4], "length_of_stay"] = 0.1          # implausibly short
    df.loc[idx[4:], "length_of_stay"] *= 6           # implausibly long
    return df


# ---------------------------------------------------------------------------
# STEP 2: Data-quality flagging — drop clinically implausible records
# before training (e.g., near-zero or extreme outlier stays).
# ---------------------------------------------------------------------------
def clean_data(df):
    df = df.copy()
    low, high = df["length_of_stay"].quantile([0.02, 0.98])
    flagged = (df["length_of_stay"] < low) | (df["length_of_stay"] > high)
    n_flagged = int(flagged.sum())
    clean = df[~flagged]
    return clean, n_flagged


def build_pipeline(model):
    preprocess = ColumnTransformer(
        [("scale", StandardScaler(), FEATURES)],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def risk_tier(predicted_days):
    if predicted_days < 3:
        return "Low", "#16a34a"
    elif predicted_days < 7:
        return "Medium", "#d97706"
    else:
        return "High", "#dc2626"


# ---------------------------------------------------------------------------
# STEP 3: Train + compare 3 models once at startup.
# ---------------------------------------------------------------------------
def train_all():
    raw_df = generate_dataset()
    df, n_flagged = clean_data(raw_df)

    X = df[FEATURES]
    y = df["length_of_stay"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    pipelines = {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = evaluate(y_test, preds)
        pipelines[name] = pipe

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_pipe = pipelines[best_name]
    best_rmse = results[best_name]["RMSE"]

    chart_b64 = make_chart(results)

    return {
        "df": df,
        "n_flagged": n_flagged,
        "results": results,
        "best_name": best_name,
        "best_pipe": best_pipe,
        "best_rmse": best_rmse,
        "chart_b64": chart_b64,
    }


def make_chart(results):
    metrics = ["MAE", "MSE", "RMSE", "R2"]
    models = list(results.keys())
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for ax, m in zip(axes, metrics):
        ax.bar(models, [results[mod][m] for mod in models], color=colors)
        ax.set_title(m, fontsize=10)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


STATE = train_all()


# ---------------------------------------------------------------------------
# STEP 4: Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST" and request.form.get("form_type") == "single":
        age = float(request.form["age"])
        severity = float(request.form["severity"])
        prior = float(request.form["prior"])
        comorbid = float(request.form["comorbid"])

        sample = pd.DataFrame([{
            "age": age,
            "severity_score": severity,
            "prior_admissions": prior,
            "comorbidities": comorbid,
        }])
        pred = float(STATE["best_pipe"].predict(sample)[0])
        rmse = STATE["best_rmse"]
        tier, color = risk_tier(pred)

        prediction = {
            "days": pred,
            "low": max(pred - rmse, 0),
            "high": pred + rmse,
            "tier": tier,
            "color": color,
            "age": age,
            "severity": severity,
            "prior": prior,
            "comorbid": comorbid,
        }

    return render_template(
        "index.html",
        results=STATE["results"],
        best_name=STATE["best_name"],
        n_flagged=STATE["n_flagged"],
        chart_b64=STATE["chart_b64"],
        prediction=prediction,
        ward_result=None,
    )


@app.route("/ward", methods=["POST"])
def ward():
    """
    Bed-capacity planning: simulate a small ward of N patients with random
    (but plausible) profiles and report total predicted bed-days needed —
    the actual industry use case for LOS models.
    """
    n_patients = int(request.form.get("n_patients", 10))
    n_patients = max(1, min(n_patients, 200))
    available_beds = int(request.form.get("available_beds", 20))

    rng = np.random.default_rng()
    sim = pd.DataFrame({
        "age": rng.integers(1, 95, n_patients),
        "severity_score": rng.integers(1, 11, n_patients),
        "prior_admissions": rng.integers(0, 8, n_patients),
        "comorbidities": rng.integers(0, 6, n_patients),
    })

    preds = STATE["best_pipe"].predict(sim[FEATURES])
    sim["predicted_los"] = preds.round(1)
    sim["risk_tier"] = [risk_tier(p)[0] for p in preds]

    total_bed_days = float(preds.sum())
    avg_los = float(preds.mean())
    high_risk_count = int((sim["risk_tier"] == "High").sum())

    # naive same-day average occupancy estimate
    implied_daily_occupancy = total_bed_days / max(n_patients, 1) * n_patients / 1
    beds_needed_today_estimate = avg_los  # avg patient occupies bed for avg_los days
    capacity_warning = total_bed_days > available_beds * 1  # simple illustrative check

    ward_result = {
        "n_patients": n_patients,
        "available_beds": available_beds,
        "total_bed_days": total_bed_days,
        "avg_los": avg_los,
        "high_risk_count": high_risk_count,
        "capacity_warning": capacity_warning,
        "table": sim.round(1).to_dict(orient="records"),
    }

    return render_template(
        "index.html",
        results=STATE["results"],
        best_name=STATE["best_name"],
        n_flagged=STATE["n_flagged"],
        chart_b64=STATE["chart_b64"],
        prediction=None,
        ward_result=ward_result,
    )


if __name__ == "__main__":
    app.run(debug=True)

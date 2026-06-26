# StayWise — Hospital Length-of-Stay Predictor

Extends the lab exercise "Develop a multiple linear regression model" — but
applied to **healthcare bed-capacity planning** instead of house prices.

## What it predicts

Given a patient's:
- **Age**
- **Diagnosis severity score** (1–10)
- **Number of prior admissions**
- **Comorbidities count**

...it predicts **expected length of hospital stay (in days)**.

## What makes this industry-relevant (not just a textbook exercise)

| Feature | Why it matters in practice |
|---|---|
| **Data quality flagging** | Clinically implausible stay durations (near-zero, extreme outliers) are detected and excluded before training — real EHR data is messy. |
| **3-model comparison** | Linear Regression, Decision Tree, Random Forest are trained and compared using MAE/MSE/RMSE/R²; the best model (lowest RMSE) is auto-selected. |
| **Confidence-aware prediction** | Shows predicted stay ± RMSE days, not a fake-precise single number. |
| **Risk tiering** | Each prediction is bucketed into Low / Medium / High risk of extended stay — directly actionable for discharge planning. |
| **Ward bed-capacity simulator** ⭐ | The actual innovation: simulate a batch of incoming patients and see **total predicted bed-days needed vs. available beds** — this is the real task hospital admin/ops teams use LOS models for, not single-patient prediction. |

## How to run in VS Code

1. Open this folder in VS Code: `File → Open Folder...`
2. Open the integrated terminal and create a virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate it:
   - Windows: `.venv\Scripts\activate`
   - macOS/Linux: `source .venv/bin/activate`
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run with **F5** (uses `.vscode/launch.json`) or:
   ```bash
   python app.py
   ```
6. Open **http://127.0.0.1:5000**

## How to run with Docker

```bash
docker build -t staywise .
docker run -p 5000:5000 staywise
```
Open **http://127.0.0.1:5000**.

## Folder structure

```
StayWise/
├── .vscode/
│   ├── launch.json
│   └── settings.json
├── templates/
│   └── index.html
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── .gitignore
```

## Using a real dataset

In `app.py`, inside `train_all()`, replace:
```python
raw_df = generate_dataset()
```
with:
```python
raw_df = pd.read_csv("your_file.csv")
# required columns: age, severity_score, prior_admissions, comorbidities, length_of_stay
```

## Possible next extensions
- Add a classification head: predict "will be readmitted within 30 days" (Y/N)
  using a confusion matrix / log loss — reuses the Ex.1 classification metrics.
- Add department/ward as a categorical feature (ICU vs General vs Maternity)
  with one-hot encoding, since LOS varies a lot by ward type.
- Replace the random ward simulator with a CSV upload of real admission data.

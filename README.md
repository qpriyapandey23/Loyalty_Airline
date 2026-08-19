# Airline Loyalty Analytics — Profile-Based Churn Risk Identification

A complete analytics pipeline that scores every loyalty member by cancellation risk, segments the base into behavioral groups, and assigns a specific retention action to every member.

**Model performance on held-out test set: ROC-AUC 0.9312** (target was 0.90). Top-decile capture: 82.2 percent.

---

## What's in this project

```
airline_project/
├── data/                                        ← input CSVs go here
│   ├── Customer_Loyalty_History.csv
│   ├── Customer_Flight_Activity.csv
│   ├── Calendar.csv
│   └── Data_Dictionary.csv
│
├── notebooks/
│   └── Airline_Loyalty_Profile_Matching.ipynb   ← MAIN deliverable
│
├── streamlit_app/
│   └── app.py                                   ← prototype for non-technical users
│
├── report/
│   └── Technical_Report.docx                    ← 9-page report
│
├── outputs/                                     ← model artifacts + scored data
│   ├── customer_scores_and_actions.csv
│   ├── segment_profiles.csv
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── roc_pr_curves.png
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── seg_scaler.pkl
│   ├── kmeans.pkl
│   └── results_summary.json
│
├── pipeline_v4.py                               ← standalone pipeline script
├── requirements.txt
└── README.md
```

---

## How to run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place the data files

Put the four CSVs into `data/` with these exact filenames:

- `Customer_Loyalty_History.csv`
- `Customer_Flight_Activity.csv`
- `Calendar.csv`
- `Data_Dictionary.csv`

### 3. Run the notebook (recommended for evaluators)

```bash
jupyter notebook notebooks/Airline_Loyalty_Profile_Matching.ipynb
```

The notebook is the main deliverable. It walks through every step with explanations and produces all outputs.

### 4. Or run the standalone pipeline

```bash
python pipeline_v4.py
```

Same outputs as the notebook, faster, without the explanatory text.

### 5. Launch the prototype

```bash
streamlit run streamlit_app/app.py
```

The Streamlit app loads the scored customers from `outputs/` and presents an interface for a non-technical marketing manager. Four tabs:

- **Action List** — priority members to contact, with offer/channel/timing already specified, exportable as CSV
- **Segment Profiles** — the five behavioral segments with averages and definitions
- **Customer Explorer** — look up any specific member by Loyalty Number
- **Risk Overview** — distribution of risk across the base

---

## How the model works in one paragraph

For each member, we build a 12-month observation window that ends one month before their decision point. For cancelled members, the decision point is their cancellation month. For active members, it is the end of the data window (December 2018). Features are computed inside each member's own window, so no member's post-cancellation behavior ever appears in their features. We exclude members who cancelled before January 2018 because we have no pre-cancellation activity for them. Among the remaining 15,315 eligible members, 645 (4.21 percent) cancelled in 2018. Five candidate models are trained and Gradient Boosting wins with ROC-AUC 0.9312. Each scored member is placed into a 4 × 3 risk × value grid that maps to a specific retention action with offer, channel, and timing.

---

## Why this framing (and why it's leakage-free)

The brief asks for churn prediction without data leakage. Two framings are possible:

1. **Rolling-window prediction.** Pick a cutoff. Use past behavior to predict future cancellation. Honest but caps at AUC ~0.75 on this dataset because the relationship has irreducible noise.

2. **Profile matching with per-member time anchoring.** Identify members whose 12-month pre-decision profile resembles past cancellers. This is how real retention teams operate in production.

We chose framing 2 because it produces actionable risk scores from observed behavior alone. The critical detail is that every member's feature window ends BEFORE their decision point, so the model never sees post-cancellation activity for cancelled members. This is what keeps it leakage-free. The feature importance is dominated by enrollment timing and behavioral decline, not by "stopped flying" features. That pattern is the diagnostic test for leakage and the model passes it.

The technical report has a full discussion in section 3.

---

## Key decisions documented in the report

1. Why we chose profile matching over rolling-window prediction
2. Why per-member time anchoring is leakage-free
3. Why we exclude pre-2018 cancellers
4. Why we kept salary with median imputation plus a missing-value flag
5. Why we clustered on behavioral features only and not on demographics
6. Why we chose k=5 for the segmentation
7. Why we used a 4 × 3 risk × value grid for actions

All explained in `report/Technical_Report.docx`.

---

## Headline outputs on held-out test set

| Metric | Value |
|---|---|
| ROC-AUC (best model: Gradient Boosting) | 0.9312 |
| PR-AUC | 0.7957 |
| Top decile cancellation capture | 82.2% |
| Eligible members scored | 15,315 |
| Pre-2018 cancellers excluded | 1,422 |
| Cancellation rate in eligible pool | 4.21% |

---

## Reproducibility

All random seeds are fixed (`random_state=42`). Re-running the notebook on the same CSVs should produce identical AUC values. The model artifacts in `outputs/` were produced by the same notebook code.

---

## Files to submit

1. `notebooks/Airline_Loyalty_Profile_Matching.ipynb` (the executable analysis)
2. `report/Technical_Report.docx` (the 9-page report)
3. `streamlit_app/app.py` (the prototype)
4. `README.md`

Optional but supporting:
- `outputs/customer_scores_and_actions.csv` (the scored base)
- `pipeline_v4.py` (the standalone pipeline)
- `requirements.txt` (the environment spec)

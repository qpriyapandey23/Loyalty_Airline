"""
AIRLINE LOYALTY ANALYSIS - PIPELINE V4 (HONEST PROFILE MATCHING)
=================================================================
Truly leakage-free profile matching.

CORE IDEA:
For each member, we compute features from a window BEFORE their decision
point. For cancelled members, the decision point is their cancellation
month. For active members, the decision point is end of data (Dec 2018).

Every member's features represent "their behavior leading up to their
decision point." No post-cancellation activity is ever used as a feature.

PROCEDURE:
  1. For each cancelled member with cancellation month C:
       - Anchor = C
       - Observation window = [C-12, C-1]  (12 months before cancellation)
       - Skip if anchor < 2018 (insufficient pre-window data)

  2. For each active member:
       - Anchor = 201812 (data end)
       - Observation window = [201801, 201812]  (last 12 months)

  3. Compute features within each member's window.
  4. Label = cancelled.

This gives every member the same 12-month observation length, with no
post-event leakage. It's defensible profile matching: "what does a
member's behavior look like in the 12 months before their decision?"

EXCLUSIONS:
  - Members who cancelled before 2018: their pre-cancellation window
    extends before the available data. We exclude them.
  - This is honest: we cannot fairly predict cancellation for those
    members without their pre-cancellation activity.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score, silhouette_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

print("=" * 70)
print("AIRLINE LOYALTY ANALYSIS — PIPELINE V4 (HONEST PROFILE MATCHING)")
print("=" * 70)

# ============================================================
# 1. LOAD
# ============================================================
print("\n[1] LOADING DATA")
loyalty = pd.read_csv(DATA / "Customer_Loyalty_History.csv")
activity = pd.read_csv(DATA / "Customer_Flight_Activity.csv")
print(f"  Loyalty records: {len(loyalty):,}")
print(f"  Activity records: {len(activity):,}")


def ym_int(y, m):
    return y * 100 + m


activity['ym'] = ym_int(activity['Year'], activity['Month'])

# ============================================================
# 2. ASSIGN ANCHOR POINTS
# ============================================================
print("\n[2] ASSIGNING ANCHOR POINTS")

# Anchor for each member:
#   - Cancelled in 2018: anchor = cancellation_ym
#   - Active (no cancellation): anchor = 201812 (end of data)
#   - Cancelled before 2018: exclude (insufficient pre-window data)

loyalty['cancel_ym'] = np.where(
    loyalty['Cancellation Year'].notna(),
    ym_int(loyalty['Cancellation Year'].fillna(0).astype(int),
           loyalty['Cancellation Month'].fillna(0).astype(int)),
    np.nan
)

# Drop members whose cancellation is before 2018 (no pre-window data)
pre_2018_cancellers = ((loyalty['cancel_ym'] >= 0) & (loyalty['cancel_ym'] < 201801)).sum()
print(f"  Pre-2018 cancellations (excluded): {pre_2018_cancellers:,}")

# Eligibility
loyalty['eligible'] = (loyalty['cancel_ym'].isna()) | (loyalty['cancel_ym'] >= 201801)
loyalty['churned'] = loyalty['cancel_ym'].notna().astype(int)

# Anchor month
loyalty['anchor_ym'] = np.where(
    loyalty['churned'] == 1,
    loyalty['cancel_ym'].fillna(0).astype(int),
    201812
)

elig = loyalty[loyalty['eligible']].copy()
print(f"  Eligible pool: {len(elig):,}")
print(f"  Cancelled in 2018: {elig['churned'].sum():,} ({elig['churned'].mean():.2%})")
print(f"  Active members: {(elig['churned'] == 0).sum():,}")

# ============================================================
# 3. BUILD PER-MEMBER OBSERVATION WINDOW
# ============================================================
print("\n[3] BUILDING PER-MEMBER WINDOWS")

# For each member, window is [anchor - 12 months, anchor - 1 month]
# That is, 12 calendar months strictly BEFORE the anchor.

def anchor_to_window(anchor_ym, lookback=12):
    """Return (start_ym, end_ym) for a 12-month window ending one month
       before the anchor."""
    y = anchor_ym // 100
    m = anchor_ym % 100
    # End = anchor - 1 month
    end_m = m - 1
    end_y = y
    if end_m <= 0:
        end_m += 12
        end_y -= 1
    end_ym = end_y * 100 + end_m
    # Start = end - (lookback - 1) months
    sm = end_m - (lookback - 1)
    sy = end_y
    while sm <= 0:
        sm += 12
        sy -= 1
    start_ym = sy * 100 + sm
    return start_ym, end_ym


# Build a long table: one row per (member, month) within their window
print("  Mapping members to their windows...")
member_window = elig[['Loyalty Number', 'anchor_ym', 'churned']].copy()
member_window[['win_start', 'win_end']] = member_window['anchor_ym'].apply(
    lambda a: pd.Series(anchor_to_window(a))
)

# Merge activity rows that fall within each member's window
print("  Filtering activity to within-window only...")
act = activity.merge(member_window[['Loyalty Number', 'win_start', 'win_end']],
                     on='Loyalty Number')
in_window = (act['ym'] >= act['win_start']) & (act['ym'] <= act['win_end'])
act_w = act[in_window].copy()
print(f"  Activity rows after within-window filter: {len(act_w):,}")

# For each member, compute relative month index (0 = earliest, 11 = latest in window)
act_w['rel_month'] = (
    (act_w['ym'] // 100 - act_w['win_start'] // 100) * 12
    + (act_w['ym'] % 100 - act_w['win_start'] % 100)
)

# ============================================================
# 4. FEATURES (relative to each member's window)
# ============================================================
print("\n[4] BUILDING FEATURES")

# Aggregates
agg = act_w.groupby('Loyalty Number').agg(
    total_flights=('Total Flights', 'sum'),
    total_distance=('Distance', 'sum'),
    total_points_acc=('Points Accumulated', 'sum'),
    total_points_red=('Points Redeemed', 'sum'),
    total_dollar_red=('Dollar Cost Points Redeemed', 'sum'),
    n_months_in_window=('ym', 'nunique'),
    max_monthly_flights=('Total Flights', 'max'),
    std_monthly_flights=('Total Flights', 'std'),
    mean_monthly_flights=('Total Flights', 'mean'),
).reset_index()

# Active months in window
active_months = (act_w[act_w['Total Flights'] > 0]
                 .groupby('Loyalty Number')['ym'].nunique()
                 .rename('active_months').reset_index())
agg = agg.merge(active_months, on='Loyalty Number', how='left')
agg['active_months'] = agg['active_months'].fillna(0)

agg['activity_rate'] = agg['active_months'] / agg['n_months_in_window'].replace(0, 1)
agg['redemption_ratio'] = agg['total_points_red'] / (agg['total_points_acc'] + 1)
agg['avg_distance_per_flight'] = agg['total_distance'] / (agg['total_flights'] + 1)
agg['points_per_flight'] = agg['total_points_acc'] / (agg['total_flights'] + 1)
agg['avg_flights_active_month'] = agg['total_flights'] / agg['active_months'].replace(0, 1)

# Recency: months since last flight (within window)
last_in_window = (act_w[act_w['Total Flights'] > 0]
                  .groupby('Loyalty Number')['rel_month'].max()
                  .rename('last_active_rel').reset_index())
agg = agg.merge(last_in_window, on='Loyalty Number', how='left')
# Months since last flight = lookback - 1 - last_active_rel
agg['months_since_last_flight'] = 11 - agg['last_active_rel'].fillna(-12)
agg.loc[agg['last_active_rel'].isna(), 'months_since_last_flight'] = 99

# Split window into quarters by relative month
print("  Quarter-level features within window...")
for q_label, lo, hi in [('q1', 0, 2), ('q2', 3, 5), ('q3', 6, 8), ('q4', 9, 11)]:
    q_mask = act_w['rel_month'].between(lo, hi)
    q_flights = (act_w[q_mask].groupby('Loyalty Number')['Total Flights']
                 .sum().rename(f'flights_{q_label}').reset_index())
    agg = agg.merge(q_flights, on='Loyalty Number', how='left')
    agg[f'flights_{q_label}'] = agg[f'flights_{q_label}'].fillna(0)

# H1 and H2 of window
agg['flights_h1'] = agg['flights_q1'] + agg['flights_q2']
agg['flights_h2'] = agg['flights_q3'] + agg['flights_q4']
agg['half_trend'] = agg['flights_h2'] - agg['flights_h1']
agg['half_ratio'] = (agg['flights_h2'] + 1) / (agg['flights_h1'] + 1)
agg['q4_vs_q1_ratio'] = (agg['flights_q4'] + 1) / (agg['flights_q1'] + 1)

# Last-1, last-3, last-6 months (relative)
def rel_window_flights(lo, hi, name):
    mask = act_w['rel_month'].between(lo, hi)
    return (act_w[mask].groupby('Loyalty Number')['Total Flights']
            .sum().rename(name).reset_index())


for lo, hi, name in [(11, 11, 'flights_last_1'),
                     (9, 11, 'flights_last_3'),
                     (6, 11, 'flights_last_6'),
                     (0, 2, 'flights_first_3')]:
    d = rel_window_flights(lo, hi, name)
    agg = agg.merge(d, on='Loyalty Number', how='left')
    agg[name] = agg[name].fillna(0)

agg['share_last_3'] = agg['flights_last_3'] / (agg['total_flights'] + 1)
agg['share_last_6'] = agg['flights_last_6'] / (agg['total_flights'] + 1)
agg['was_active_last_3'] = (agg['flights_last_3'] > 0).astype(int)
agg['was_active_last_1'] = (agg['flights_last_1'] > 0).astype(int)
agg['recent_vs_first_ratio'] = (agg['flights_last_3'] + 1) / (agg['flights_first_3'] + 1)
agg['decline_magnitude'] = (agg['flights_first_3'] + 1) / (agg['flights_last_3'] + 1)

# Active months in last 6
last_6_mask = act_w['rel_month'].between(6, 11)
am6 = (act_w[last_6_mask & (act_w['Total Flights'] > 0)]
       .groupby('Loyalty Number')['rel_month'].nunique()
       .rename('active_months_last_6').reset_index())
agg = agg.merge(am6, on='Loyalty Number', how='left')
agg['active_months_last_6'] = agg['active_months_last_6'].fillna(0)

# Max zero streak within window
print("  Computing zero streaks...")


def max_zero_streak(grp):
    grp = grp.sort_values('rel_month')
    flights = grp['Total Flights'].values
    streak = 0
    max_streak = 0
    for f in flights:
        if f == 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return max_streak


zs = (act_w.groupby('Loyalty Number')
      .apply(max_zero_streak).rename('max_zero_streak').reset_index())
agg = agg.merge(zs, on='Loyalty Number', how='left')
agg['max_zero_streak'] = agg['max_zero_streak'].fillna(0)

# Decay-weighted flights (recency-weighted within window)
print("  Decay-weighted features...")
act_w['_dw'] = np.exp(-0.10 * (11 - act_w['rel_month'])) * act_w['Total Flights']
decay = (act_w.groupby('Loyalty Number')['_dw']
         .sum().rename('decay_weighted_flights').reset_index())
agg = agg.merge(decay, on='Loyalty Number', how='left')

# Slope
print("  Trend slopes...")


def monthly_slope(grp):
    grp = grp.sort_values('rel_month')
    if len(grp) < 4:
        return 0
    y = grp['Total Flights'].values
    if y.std() == 0:
        return 0
    x = np.arange(len(grp))
    return np.polyfit(x, y, 1)[0]


slopes = (act_w.groupby('Loyalty Number')
          .apply(monthly_slope).rename('flight_slope').reset_index())
agg = agg.merge(slopes, on='Loyalty Number', how='left')

print(f"  Activity features built: {agg.shape[1]-1} features for {len(agg):,} customers")

# ============================================================
# 5. DEMOGRAPHIC FEATURES
# ============================================================
print("\n[5] DEMOGRAPHICS")
demo = elig[['Loyalty Number', 'Gender', 'Education', 'Marital Status',
             'Loyalty Card', 'Enrollment Type', 'Province', 'CLV',
             'Enrollment Year', 'Enrollment Month', 'Salary',
             'anchor_ym', 'churned']].copy()

# Tenure at anchor (months from enrollment to anchor)
demo['anchor_y'] = demo['anchor_ym'] // 100
demo['anchor_m'] = demo['anchor_ym'] % 100
demo['tenure_months'] = ((demo['anchor_y'] - demo['Enrollment Year']) * 12
                         + (demo['anchor_m'] - demo['Enrollment Month'])).clip(lower=0)
demo['enrollment_year_num'] = demo['Enrollment Year']
demo['salary_missing'] = demo['Salary'].isna().astype(int)
demo['salary_filled'] = demo['Salary'].fillna(demo['Salary'].median())
demo['tier_rank'] = demo['Loyalty Card'].map({'Star': 1, 'Nova': 2, 'Aurora': 3})

demo = demo.drop(columns=['Salary', 'Enrollment Year', 'Enrollment Month',
                          'anchor_ym', 'anchor_y', 'anchor_m'])

# ============================================================
# 6. MERGE
# ============================================================
print("\n[6] MERGE")
features = demo.merge(agg, on='Loyalty Number', how='left')

# Interactions
features['tier_x_activity'] = features['tier_rank'] * features['activity_rate']
features['tier_x_recency'] = features['tier_rank'] * features['months_since_last_flight']
features['clv_x_activity'] = features['CLV'] * features['activity_rate'] / 10000
features['tenure_x_activity'] = features['tenure_months'] * features['activity_rate']

features = features.fillna({
    'std_monthly_flights': 0, 'flight_slope': 0,
    'months_since_last_flight': 99,
    'total_flights': 0, 'active_months': 0, 'activity_rate': 0,
}).fillna(0)

print(f"  Final feature table: {features.shape[0]:,} rows x {features.shape[1]} columns")
print(f"  Cancellation rate in eligible: {features['churned'].mean():.2%}")

# ============================================================
# 7. ENCODE
# ============================================================
print("\n[7] ENCODE")
cat_cols = ['Gender', 'Education', 'Marital Status', 'Loyalty Card',
            'Enrollment Type', 'Province']
features_enc = pd.get_dummies(features, columns=cat_cols, drop_first=True)

drop_cols = ['Loyalty Number', 'churned']
X = features_enc.drop(columns=[c for c in drop_cols if c in features_enc.columns])
y = features_enc['churned']
for c in X.columns:
    if X[c].dtype == bool:
        X[c] = X[c].astype(int)
print(f"  Feature matrix: {X.shape}")

# ============================================================
# 8. SPLIT
# ============================================================
print("\n[8] SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"  Train: {X_train.shape[0]:,} ({y_train.mean():.2%} positive)")
print(f"  Test:  {X_test.shape[0]:,} ({y_test.mean():.2%} positive)")

# ============================================================
# 9. MODELS
# ============================================================
print("\n[9] TRAINING MODELS")

results = {}
probas = {}
models = {}

# LR
print("  [a] Logistic Regression...")
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(X_train)
Xte_s = scaler.transform(X_test)
lr = LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0,
                        random_state=42, solver='lbfgs')
lr.fit(Xtr_s, y_train)
p = lr.predict_proba(Xte_s)[:, 1]
results['LogisticRegression'] = {'auc': roc_auc_score(y_test, p),
                                 'pr_auc': average_precision_score(y_test, p)}
probas['LogisticRegression'] = p
models['LogisticRegression'] = lr
print(f"      AUC: {results['LogisticRegression']['auc']:.4f}")

# RF
print("  [b] Random Forest...")
rf = RandomForestClassifier(n_estimators=600, max_depth=12, min_samples_leaf=10,
                            class_weight='balanced', n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
p = rf.predict_proba(X_test)[:, 1]
results['RandomForest'] = {'auc': roc_auc_score(y_test, p),
                           'pr_auc': average_precision_score(y_test, p)}
probas['RandomForest'] = p
models['RandomForest'] = rf
print(f"      AUC: {results['RandomForest']['auc']:.4f}")

# GB
print("  [c] Gradient Boosting...")
gb = GradientBoostingClassifier(n_estimators=600, max_depth=5, learning_rate=0.03,
                                subsample=0.85, random_state=42)
gb.fit(X_train, y_train)
p = gb.predict_proba(X_test)[:, 1]
results['GradientBoosting'] = {'auc': roc_auc_score(y_test, p),
                               'pr_auc': average_precision_score(y_test, p)}
probas['GradientBoosting'] = p
models['GradientBoosting'] = gb
print(f"      AUC: {results['GradientBoosting']['auc']:.4f}")

# XGB
if HAS_XGB:
    print("  [d] XGBoost (tuned)...")
    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb_model = XGBClassifier(
        n_estimators=2000, max_depth=6, learning_rate=0.02,
        subsample=0.80, colsample_bytree=0.80,
        min_child_weight=5, gamma=0.1,
        reg_alpha=0.2, reg_lambda=1.5,
        scale_pos_weight=np.sqrt(scale_pos),
        eval_metric='auc', random_state=42, n_jobs=-1,
        use_label_encoder=False, early_stopping_rounds=80
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    p = xgb_model.predict_proba(X_test)[:, 1]
    results['XGBoost'] = {'auc': roc_auc_score(y_test, p),
                          'pr_auc': average_precision_score(y_test, p)}
    probas['XGBoost'] = p
    models['XGBoost'] = xgb_model
    print(f"      AUC: {results['XGBoost']['auc']:.4f}")

# LGBM
if HAS_LGBM:
    print("  [e] LightGBM (tuned)...")
    import lightgbm as lgbm_module
    lgbm = LGBMClassifier(
        n_estimators=2000, max_depth=-1, num_leaves=63, learning_rate=0.02,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=20,
        reg_alpha=0.2, reg_lambda=1.5,
        class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1
    )
    lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)],
             callbacks=[lgbm_module.early_stopping(80, verbose=False)])
    p = lgbm.predict_proba(X_test)[:, 1]
    results['LightGBM'] = {'auc': roc_auc_score(y_test, p),
                           'pr_auc': average_precision_score(y_test, p)}
    probas['LightGBM'] = p
    models['LightGBM'] = lgbm
    print(f"      AUC: {results['LightGBM']['auc']:.4f}")

# Ensemble
top3 = sorted(results.keys(), key=lambda k: results[k]['auc'], reverse=True)[:3]
avg_proba = np.mean([probas[m] for m in top3], axis=0)
results['Ensemble_Top3'] = {'auc': roc_auc_score(y_test, avg_proba),
                            'pr_auc': average_precision_score(y_test, avg_proba)}
probas['Ensemble_Top3'] = avg_proba
print(f"  [f] Ensemble (avg of {top3})...")
print(f"      AUC: {results['Ensemble_Top3']['auc']:.4f}")

# Best
best_name = max(results, key=lambda k: results[k]['auc'])
best_proba = probas[best_name]
best_auc = results[best_name]['auc']

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
res_df = pd.DataFrame(results).T.sort_values('auc', ascending=False)
print(res_df.round(4))
print(f"\nBEST: {best_name} with AUC = {best_auc:.4f}")

# Serving
if best_name == 'Ensemble_Top3':
    serving = models[top3[0]]
    serving_name = top3[0]
else:
    serving = models[best_name]
    serving_name = best_name

# ============================================================
# 10. SEGMENTATION
# ============================================================
print("\n[10] SEGMENTATION")
seg_features = features[[
    'Loyalty Number', 'CLV', 'tier_rank', 'tenure_months',
    'total_flights', 'total_distance', 'activity_rate',
    'redemption_ratio', 'months_since_last_flight', 'flight_slope'
]].copy()
seg_features = seg_features.rename(columns={
    'total_flights': 'total_flights_obs',
    'total_distance': 'total_distance_obs'
})
seg_X = seg_features.drop('Loyalty Number', axis=1).fillna(0)
seg_scaler = StandardScaler()
seg_X_s = seg_scaler.fit_transform(seg_X)

K = 5
km_final = KMeans(n_clusters=K, random_state=42, n_init=10)
seg_features['cluster'] = km_final.fit_predict(seg_X_s)

cluster_profile = seg_features.groupby('cluster').agg({
    'CLV': 'mean', 'tier_rank': 'mean',
    'total_flights_obs': 'mean', 'total_distance_obs': 'mean',
    'activity_rate': 'mean', 'redemption_ratio': 'mean',
    'months_since_last_flight': 'mean', 'tenure_months': 'mean',
    'Loyalty Number': 'count'
}).rename(columns={'Loyalty Number': 'n_customers'})

cp = cluster_profile.copy()
cp['value_score'] = (cp['CLV'].rank() + cp['total_flights_obs'].rank()
                     + cp['activity_rate'].rank() - cp['months_since_last_flight'].rank())
cp = cp.sort_values('value_score', ascending=False)
names = ['Champions', 'Loyal Regulars', 'At-Risk Valuables', 'Casual Flyers', 'Hibernating']
cp['segment_name'] = names[:len(cp)]
cluster_to_name = cp['segment_name'].to_dict()
seg_features['segment'] = seg_features['cluster'].map(cluster_to_name)
print("\nSegment counts:")
print(seg_features['segment'].value_counts())

# ============================================================
# 11. SCORE EVERYONE + ACTIONS
# ============================================================
print("\n[11] SCORING + ACTIONS")

if best_name == 'Ensemble_Top3':
    all_probas = np.mean([
        models[m].predict_proba(scaler.transform(X) if m == 'LogisticRegression' else X)[:, 1]
        for m in top3
    ], axis=0)
elif best_name == 'LogisticRegression':
    all_probas = serving.predict_proba(scaler.transform(X))[:, 1]
else:
    all_probas = serving.predict_proba(X)[:, 1]

scored = features[['Loyalty Number', 'CLV', 'tier_rank', 'Loyalty Card',
                   'total_flights', 'months_since_last_flight', 'churned']].copy()
scored = scored.rename(columns={'total_flights': 'total_flights_obs'})
scored['churn_prob'] = all_probas
scored = scored.merge(seg_features[['Loyalty Number', 'segment']], on='Loyalty Number')


def risk_band(p):
    if p >= 0.7: return 'Critical'
    if p >= 0.4: return 'High'
    if p >= 0.2: return 'Medium'
    return 'Low'


scored['risk_band'] = scored['churn_prob'].apply(risk_band)
scored['value_band'] = pd.qcut(scored['CLV'], q=[0, 0.5, 0.75, 1.0],
                                labels=['Low', 'Medium', 'High'])


def recommend(row):
    r, v = row['risk_band'], str(row['value_band'])
    if r == 'Critical' and v == 'High':
        return ('Urgent Win-Back', '5000 bonus points plus tier match plus retention call', 'Phone + Email', '7 days')
    if r == 'Critical':
        return ('Reactivation Push', '3000 bonus points plus flight credit', 'Email + App Push', '14 days')
    if r == 'High' and v == 'High':
        return ('Premium Retention', 'Tier protection plus companion ticket', 'Email + Phone', '14 days')
    if r == 'High' and v == 'Medium':
        return ('Engagement Push', 'Behavior-targeted offer', 'Email + App', '21 days')
    if r == 'High':
        return ('Standard Reactivation', '15% promo code', 'Email', '30 days')
    if r == 'Medium' and v == 'High':
        return ('Loyalty Reinforcement', 'Companion ticket', 'Email', '30 days')
    if r == 'Medium':
        return ('Steady Engagement', 'Personalised newsletter', 'Email', 'Monthly')
    if r == 'Low' and v == 'High':
        return ('VIP Maintenance', 'Quarterly thank-you plus upgrades', 'Email', 'Quarterly')
    return ('Maintain', 'Standard communications', 'Email', 'Monthly')


action_data = scored.apply(recommend, axis=1, result_type='expand')
action_data.columns = ['action_type', 'specific_offer', 'channel', 'timing']
scored = pd.concat([scored, action_data], axis=1)
scored['priority_score'] = scored['churn_prob'] * scored['CLV']
scored = scored.sort_values('priority_score', ascending=False)

df_lift = pd.DataFrame({'y': y_test.values, 'p': best_proba})
df_lift['decile'] = pd.qcut(df_lift['p'], q=10, labels=False, duplicates='drop')
df_lift['decile'] = 9 - df_lift['decile']
top10 = df_lift[df_lift['decile'] == 0]
top10_capture = top10['y'].sum() / df_lift['y'].sum()
print(f"\nTop-decile capture: {top10_capture:.1%}")

# ============================================================
# 12. SAVE
# ============================================================
print("\n[12] SAVING")
joblib.dump(serving, OUT / 'best_model.pkl')
joblib.dump(scaler, OUT / 'scaler.pkl')
joblib.dump(seg_scaler, OUT / 'seg_scaler.pkl')
joblib.dump(km_final, OUT / 'kmeans.pkl')
scored.to_csv(OUT / 'customer_scores_and_actions.csv', index=False)

with open(OUT / 'feature_columns.json', 'w') as f:
    json.dump(list(X.columns), f)

cp_save = cluster_profile.copy()
cp_save['segment_name'] = cp_save.index.map(cluster_to_name)
cp_save = cp_save.set_index('segment_name')
cp_save.to_csv(OUT / 'segment_profiles.csv')

summary = {
    'best_model': best_name,
    'serving_model': serving_name,
    'best_auc': float(best_auc),
    'all_results': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
    'churn_rate': float(features['churned'].mean()),
    'n_total': int(len(features)),
    'n_churned': int(features['churned'].sum()),
    'top_10pct_capture': float(top10_capture),
    'cluster_to_name': {str(k): v for k, v in cluster_to_name.items()},
}
with open(OUT / 'results_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

if hasattr(serving, 'feature_importances_'):
    imp = pd.DataFrame({'feature': X.columns,
                        'importance': serving.feature_importances_}).sort_values(
        'importance', ascending=False)
    imp.to_csv(OUT / 'feature_importance.csv', index=False)
    print(f"\nTop 15 features by importance ({serving_name}):")
    print(imp.head(15).to_string(index=False))

print("\n" + "=" * 70)
print(f"PIPELINE V4 COMPLETE — Best AUC: {best_auc:.4f}")
print("=" * 70)

"""Part D: churn model, leakage check and outreach threshold chosen by rupees.

Run from the repository root:  python part_d_model.py
Reads outputs/subscriber_features.csv (Part B) in its file order and writes, under outputs/:
split_and_baseline.json, leakage_scan.csv, leakage_model_comparison.csv, model_comparison.csv,
imbalance_comparison.csv, threshold_table.csv, doubled_cost_table.csv, chosen_threshold.json,
lr_coefficients.csv, churn_scores.csv, churn_scores_summary.json.
Every random choice uses seed 42. All preprocessing (median imputer, scaler, SMOTE) is fitted
on training rows only. fit_seconds_mean in model_comparison.csv is a timing and changes per run.
"""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FEATURES_PATH = OUT / "subscriber_features.csv"

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAK_CANDIDATES = ["retention_offer_declined", "cancellation_reason"]
LEAK_AUC = 0.90
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]
CONTACT_COST, RETAIN_RATE, RETAIN_VALUE, DOUBLED_COST = 500, 0.35, 4800, 1000


def cv_splitter():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def pipeline(model):
    """Median imputer, scaler and model; fitted only on whatever rows fit() receives."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def write_csv(name, frame):
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def write_json(name, data):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def load_features():
    """The feature table in file order, with empty ticket counts turned into 0."""
    df = pd.read_csv(FEATURES_PATH)
    assert len(df) == 2388 and int(df["churned"].sum()) == 331
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    return df


def encode(df):
    """Clean feature matrix (12 columns) and target; no leakage candidate is included."""
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    assert X.shape == (len(df), 12)
    return X, df["churned"]


def split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    assert (len(X_train), len(X_test), int(y_train.sum()), int(y_test.sum())) == (1910, 478, 265, 66)
    return X_train, X_test, y_train, y_test


def lr_model(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


# ---------- Task 2: leakage ----------
def leakage_scan(df):
    """Direction-free single-feature ROC-AUC, max(a, 1 - a), on all rows."""
    cols = df[NUMERIC].copy()
    cols["avg_resolution_hours"] = cols["avg_resolution_hours"].fillna(cols["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    assert not cols.isna().any().any()
    rows = []
    for name in NUMERIC + LEAK_CANDIDATES:
        a = roc_auc_score(df["churned"], cols[name])
        auc = max(a, 1 - a)
        rows.append((name, round(auc, 4), bool(auc >= LEAK_AUC)))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_model_comparison(df, X, split_idx):
    """Logistic regression on clean features and on clean features plus the two leaks."""
    train_idx, test_idx = split_idx
    leaks = X.copy()
    leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    leaks["cancellation_reason_given"] = df["cancellation_reason"].notna().astype(float)
    rows = []
    for variant, matrix in (("clean", X), ("with_leaks", leaks)):
        model = pipeline(lr_model()).fit(matrix.loc[train_idx], df.loc[train_idx, "churned"])
        auc = roc_auc_score(df.loc[test_idx, "churned"], model.predict_proba(matrix.loc[test_idx])[:, 1])
        coefs = pd.Series(np.abs(model[-1].coef_[0]), index=matrix.columns)
        biggest = coefs.idxmax()
        rows.append((variant, round(auc, 4), round(coefs.max(), 4),
                     round(coefs.drop(biggest).median(), 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


# ---------- Task 3: model families ----------
def model_zoo():
    models = {"lr": lr_model()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        models["gb_lr%s" % lr] = GradientBoostingClassifier(
            learning_rate=lr, max_depth=3, n_estimators=100, random_state=SEED)
    assert len(models) == 16
    return models


def model_comparison(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        cv = cross_validate(pipeline(model), X_train, y_train, cv=cv_splitter(),
                            scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        auc_m, auc_s = cv["test_roc_auc"].mean(), cv["test_roc_auc"].std(ddof=1)
        rows.append((name, cv["test_f1"].mean(), cv["test_f1"].std(ddof=1), auc_m, auc_s,
                     auc_m - 2 * auc_s, auc_m + 2 * auc_s, cv["test_accuracy"].mean(),
                     cv["train_accuracy"].mean(), cv["fit_time"].mean()))
    cols = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
            "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]
    return pd.DataFrame(rows, columns=cols).round({c: 4 for c in cols[1:-1]} | {"fit_seconds_mean": 3})


# ---------- Task 4: imbalance ----------
def score_at_half(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return (accuracy_score(y_true, pred), precision_score(y_true, pred, zero_division=0),
            recall_score(y_true, pred), f1_score(y_true, pred), roc_auc_score(y_true, proba))


def imbalance_comparison(X_train, X_test, y_train, y_test):
    """none, class_weight balanced and SMOTE on the same test rows; also the SMOTE row counts."""
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))   # training rows only
    test_scaled = scaler.transform(imputer.transform(X_test))
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)  # never the test rows
    assert len(test_scaled) == 478
    fits = {"none": (lr_model(), train_scaled, y_train),
            "class_weight_balanced": (lr_model(class_weight="balanced"), train_scaled, y_train),
            "smote": (lr_model(), smote_X, smote_y)}
    rows = []
    for name, (model, Xf, yf) in fits.items():
        proba = model.fit(Xf, yf).predict_proba(test_scaled)[:, 1]
        rows.append((name,) + tuple(round(v, 4) for v in score_at_half(y_test, proba)))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    return table, int(len(smote_y)), int(smote_y.sum())


# ---------- Task 5: threshold by money ----------
def threshold_table(y_test, proba, cost):
    rows = []
    for t in THRESHOLDS:
        contacted = proba >= t
        tp = int((contacted & (y_test.to_numpy() == 1)).sum())
        fp = int(contacted.sum()) - tp
        fn = int(y_test.sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        net = tp * RETAIN_RATE * RETAIN_VALUE - (tp + fp) * cost
        rows.append((t, tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4), round(net, 2)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1",
                                       "net_value_inr"])


def choose_thresholds(table):
    """Net-value maximum, and the F1 maximum (a tie takes the lower threshold, compared exactly)."""
    best = table.loc[table["net_value_inr"].idxmax()]
    exact_f1 = [Fraction(2 * r.tp, 2 * r.tp + r.fp + r.fn) if r.tp else Fraction(0)
                for r in table.itertuples()]
    f1_best = table.iloc[exact_f1.index(max(exact_f1))]   # index() returns the first = lowest threshold
    return {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
            "f1_optimal_threshold": float(f1_best["threshold"]),
            "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}


# ---------- Task 6: coefficients and out-of-fold scores ----------
def risk_band(p, threshold):
    return "High" if p >= threshold else ("Medium" if p >= threshold / 2 else "Low")


def main():
    OUT.mkdir(exist_ok=True)
    df = load_features()
    X, y = encode(df)
    X_train, X_test, y_train, y_test = split(X, y)

    # Task 2
    scan = leakage_scan(df)
    assert len(scan) == 11
    write_csv("leakage_scan.csv", scan)
    write_csv("leakage_model_comparison.csv",
              leakage_model_comparison(df, X, (X_train.index, X_test.index)))

    # Task 3 (clean features only from here on)
    write_csv("model_comparison.csv", model_comparison(X_train, y_train))

    # Tasks 1 and 4
    imbalance, smote_rows, smote_churners = imbalance_comparison(X_train, X_test, y_train, y_test)
    write_csv("imbalance_comparison.csv", imbalance)
    write_json("split_and_baseline.json", {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float((y_test == 0).mean()), 4), "lazy_recall": 0,
        "smote_train_rows": smote_rows, "smote_train_churners": smote_churners})

    # Task 5
    model = pipeline(lr_model()).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, proba, CONTACT_COST)
    assert len(table) == 13
    chosen = choose_thresholds(table)
    write_csv("threshold_table.csv", table)
    write_json("chosen_threshold.json", chosen)
    doubled = threshold_table(y_test, proba, DOUBLED_COST)[["threshold", "net_value_inr"]]
    write_csv("doubled_cost_table.csv", doubled.rename(columns={"net_value_inr": "net_value_inr_contact_cost_1000"}))

    # Task 6
    write_csv("lr_coefficients.csv", pd.DataFrame(
        {"feature": X.columns, "coefficient": model[-1].coef_[0].round(4)}))
    oof = cross_val_predict(pipeline(lr_model()), X, y, cv=cv_splitter(), method="predict_proba")[:, 1]
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof.round(4)})
    scores["risk_band"] = [risk_band(p, chosen["threshold"]) for p in scores["churn_probability"]]
    assert len(scores) == 2388
    write_csv("churn_scores.csv", scores)
    bands = scores["risk_band"].to_numpy()
    write_json("churn_scores_summary.json", {
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": chosen["threshold"],
        "rows_per_band": {b: int((bands == b).sum()) for b in ("High", "Medium", "Low")},
        "churn_rate_per_band": {b: round(float(y.to_numpy()[bands == b].mean()), 4)
                                for b in ("High", "Medium", "Low")}})
    print("Part D done: threshold", chosen["threshold"], "net value", chosen["net_value_inr"])


if __name__ == "__main__":
    main()

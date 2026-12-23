"""Part C: statistical evidence on Part A's clean tickets.

Run from the repository root:  python part_c_stats.py
Task 1: descriptive statistics and outlier counts for resolution_hours of the closed tickets,
written to outputs/descriptives.csv and outputs/outliers.csv.
Task 2: three samples of about 400 closed tickets (outputs/sampling.csv) and a central limit
theorem experiment (outputs/clt.json).
Task 3: five hypothesis tests at alpha = 0.05 (outputs/hypothesis_tests.csv).
Task 4: 95% confidence intervals per metro city (outputs/confidence_intervals.csv) and simulated
Type I error / power (outputs/error_rates.csv).
Task 5 lives in charts.py and tests/test_charts.py.
"""
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
DESCRIPTIVES_PATH = os.path.join("outputs", "descriptives.csv")
OUTLIERS_PATH = os.path.join("outputs", "outliers.csv")
SAMPLING_PATH = os.path.join("outputs", "sampling.csv")
CLT_PATH = os.path.join("outputs", "clt.json")
AGENTS_PATH = os.path.join("data", "agents.csv")
HYPOTHESIS_PATH = os.path.join("outputs", "hypothesis_tests.csv")
CI_PATH = os.path.join("outputs", "confidence_intervals.csv")
ERROR_RATES_PATH = os.path.join("outputs", "error_rates.csv")

IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
Z_THRESHOLD = 3

SAMPLE_SIZE = 400
SAMPLE_SEED = 7
CLT_SEED = 42
CLT_SAMPLES = 500
CLT_SAMPLE_SIZE = 50

ALPHA = 0.05
H0_MEAN = 24
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ERROR_SEED = 11
ERROR_STUDIES = 2000
ERROR_SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]


def load_tickets():
    """All clean tickets; the file is only read, never written."""
    return pd.read_csv(TICKETS_PATH)


def closed_resolution_hours(tickets):
    """resolution_hours of the closed tickets (non-empty value), in file row order, as floats."""
    hours = pd.to_numeric(tickets["resolution_hours"], errors="raise")
    return hours[hours.notna()].astype(float).reset_index(drop=True)


def closed_tickets(tickets):
    """The closed tickets (non-empty resolution_hours) as a DataFrame in file row order."""
    hours = pd.to_numeric(tickets["resolution_hours"], errors="raise")
    closed = tickets[hours.notna()].copy()
    closed["resolution_hours"] = hours[hours.notna()].astype(float)
    return closed.reset_index(drop=True)


def descriptives(values):
    """The eight metrics of Task 1, in file order."""
    return [
        ("n", int(values.count())),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", values.quantile(0.25)),
        ("q3", values.quantile(0.75)),
    ]


def outlier_counts(values):
    """IQR rule (values strictly above Q3 + k * IQR) and z-score rule (|z| > 3, population sd)."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    rows = [("IQR", k, int((values > q3 + k * iqr).sum())) for k in IQR_MULTIPLIERS]
    z = (values - values.mean()) / values.std(ddof=0)
    rows.append(("z_score", Z_THRESHOLD, int((z.abs() > Z_THRESHOLD).sum())))
    return rows


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def fmt(x):
    """Whole numbers stay integers; other numbers are rounded to 4 decimals."""
    return x if isinstance(x, (int, np.integer)) else round(float(x), 4)


def task1_descriptives_and_outliers(values):
    write_csv(DESCRIPTIVES_PATH, ["metric", "value"],
              [(m, fmt(v)) for m, v in descriptives(values)])
    write_csv(OUTLIERS_PATH, ["method", "parameter", "count"], outlier_counts(values))


def city_shares(df):
    return df["city"].value_counts(normalize=True)


def sample_row(method, sample, population_mean, population_shares):
    """n, |sample mean - population mean| and the total variation distance of the city shares."""
    mean_error = abs(sample["resolution_hours"].mean() - population_mean)
    diff = city_shares(sample).reindex(population_shares.index, fill_value=0.0) - population_shares
    return (method, len(sample), mean_error, 0.5 * diff.abs().sum())


def sampling_experiment(df):
    """srs, stratified (proportional by city) and convenience samples of about 400 tickets."""
    population_mean = df["resolution_hours"].mean()
    population_shares = city_shares(df)
    srs = df.sample(SAMPLE_SIZE, random_state=SAMPLE_SEED)
    stratified = df.groupby("city", group_keys=False).sample(
        frac=SAMPLE_SIZE / len(df), random_state=SAMPLE_SEED)
    convenience = df.sort_values(["city", "ticket_id"]).head(SAMPLE_SIZE)
    samples = [("srs", srs), ("stratified", stratified), ("convenience", convenience)]
    return [sample_row(m, s, population_mean, population_shares) for m, s in samples]


def clt_experiment(values):
    """500 samples of 50 drawn with replacement from the values in file row order."""
    rng = np.random.default_rng(CLT_SEED)
    arr = values.to_numpy()
    means = np.array([rng.choice(arr, size=CLT_SAMPLE_SIZE, replace=True).mean()
                      for _ in range(CLT_SAMPLES)])
    empirical = float(means.std(ddof=1))
    theoretical = float(values.std(ddof=0) / np.sqrt(CLT_SAMPLE_SIZE))
    return {
        "empirical_sd_of_means": round(empirical, 4),
        "theoretical_se": round(theoretical, 4),
        "ratio": round(empirical / theoretical, 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(float(values.skew()), 4),
    }


def task2_sampling_and_clt(df):
    rows = [(m, n, fmt(e), fmt(t)) for m, n, e, t in sampling_experiment(df)]
    write_csv(SAMPLING_PATH, ["method", "n", "mean_error", "city_tvd"], rows)
    with open(CLT_PATH, "w", encoding="utf-8", newline="") as f:
        json.dump(clt_experiment(df["resolution_hours"]), f, indent=2)
        f.write("\n")


def t_test_row(test_id, description, t, df):
    """Two-sided t-test result row; the p-value comes from scipy's t distribution."""
    p = 2 * stats.t.sf(abs(t), df)
    return (test_id, description, t, df, p, decision(p))


def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, agents):
    """T1 to T5 on the closed tickets (df) and the agents file."""
    hours = df["resolution_hours"].to_numpy()
    n = len(hours)
    rows = []

    # T1: one-sample t, H0 mean = 24
    t1 = (hours.mean() - H0_MEAN) / (hours.std(ddof=1) / np.sqrt(n))
    rows.append(t_test_row("T1", "One-sample t-test: mean resolution hours = 24 (two-sided)",
                           t1, n - 1))

    # T2: weekday vs weekend, Welch standard error with the brief's simplified df n1 + n2 - 2
    weekday = pd.to_datetime(df["created_at"]).dt.day_of_week < 5
    a, b = hours[weekday.to_numpy()], hours[~weekday.to_numpy()]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t2 = (a.mean() - b.mean()) / se
    rows.append(t_test_row("T2", "Two-sample t-test: weekday vs weekend mean resolution hours",
                           t2, len(a) + len(b) - 2))

    # T3: paired t on the 30 agents, hours_before - hours_after
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rows.append(t_test_row("T3", "Paired t-test: agent hours_before - hours_after = 0",
                           t3, len(d) - 1))

    # T4: one-way ANOVA across the four metro cities; df column = between-groups df
    metro = df[df["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METRO_CITIES]
    f, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "One-way ANOVA: mean resolution hours equal across four metro cities",
                 f, len(groups) - 1, p4, decision(p4)))

    # T5: chi-square independence, city x channel (four metro cities)
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "Chi-square independence: channel mix vs city (four metro cities)",
                 chi2, int(dof), p5, decision(p5)))
    return rows


def confidence_intervals(df):
    """95% t interval for the mean resolution hours of each metro city."""
    rows = []
    for city in METRO_CITIES:
        x = df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        n = len(x)
        mean = x.mean()
        half = stats.t.ppf(1 - ALPHA / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, mean, mean - half, mean + half))
    return rows


def error_rates(values):
    """Share of 2,000 simulated studies that reject H0 mean = 24, for each scenario.

    The population is the closed-ticket hours shifted to the scenario's true mean; every
    scenario starts a fresh default_rng(11)."""
    arr = values.to_numpy()
    rows = []
    for true_mean, size in ERROR_SCENARIOS:
        population = arr - arr.mean() + true_mean
        rng = np.random.default_rng(ERROR_SEED)
        critical = stats.t.ppf(1 - ALPHA / 2, size - 1)
        rejected = 0
        for _ in range(ERROR_STUDIES):
            sample = rng.choice(population, size=size, replace=True)
            t = (sample.mean() - H0_MEAN) / (sample.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > critical
        rows.append((true_mean, size, rejected / ERROR_STUDIES))
    return rows


def fmt_p(p):
    """p-values keep six significant digits so tiny values do not collapse to 0."""
    return float("%.6g" % p)


def task3_hypothesis_tests(df):
    agents = pd.read_csv(AGENTS_PATH)
    rows = [(i, d, fmt(t), df_, fmt_p(p), dec) for i, d, t, df_, p, dec in hypothesis_tests(df, agents)]
    write_csv(HYPOTHESIS_PATH, ["test_id", "description", "statistic", "df", "p_value", "decision"], rows)


def task4_intervals_and_error_rates(df):
    write_csv(CI_PATH, ["city", "n", "mean", "ci_low", "ci_high"],
              [(c, n, fmt(m), fmt(lo), fmt(hi)) for c, n, m, lo, hi in confidence_intervals(df)])
    write_csv(ERROR_RATES_PATH, ["true_mean", "sample_size", "rejection_rate"],
              [(m, n, fmt(r)) for m, n, r in error_rates(df["resolution_hours"])])


def main():
    tickets = load_tickets()
    values = closed_resolution_hours(tickets)
    task1_descriptives_and_outliers(values)
    closed = closed_tickets(tickets)
    task2_sampling_and_clt(closed)
    task3_hypothesis_tests(closed)
    task4_intervals_and_error_rates(closed)
    print("closed tickets:", len(values))


if __name__ == "__main__":
    main()

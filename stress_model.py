"""Stress-level estimate from everyday health metrics.

Trained on the Sleep Health and Lifestyle dataset: 374 rows, but only 106 distinct
feature rows, covering ages 27-59 and sleep of 5.8-8.5 h. Inputs outside what the
model has seen are flagged as less reliable rather than presented as fact, and the
reported accuracy comes from a hold-out split that keeps duplicate rows together.
"""
import logging
import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

log = logging.getLogger(__name__)

DATA_PATH = Path(__file__).parent / "data" / "Sleep_health_and_lifestyle_dataset.csv"
FEATURES = ["Gender", "Age", "Sleep Duration", "Physical Activity Level", "Heart Rate", "Systolic BP", "Diastolic BP"]
GENDERS = ("Male", "Female", "Other")

# Form fields: single source for server validation and the form's min/max attributes.
FIELDS = {
    "age": dict(label="Age", unit="years", min=18, max=100, step=1, required=True, column="Age"),
    "sleep_duration": dict(label="Sleep", unit="hours/night", min=2, max=14, step=0.1, required=True,
                           column="Sleep Duration"),
    "activity": dict(label="Physical activity", unit="min/day", min=0, max=300, step=1, required=True,
                     column="Physical Activity Level"),
    "heart_rate": dict(label="Resting heart rate", unit="bpm", min=35, max=150, step=1, required=False,
                       column="Heart Rate"),
    "systolic": dict(label="Systolic blood pressure", unit="mmHg", min=70, max=250, step=1, required=False,
                     column="Systolic BP"),
    "diastolic": dict(label="Diastolic blood pressure", unit="mmHg", min=40, max=150, step=1, required=False,
                      column="Diastolic BP"),
}

WHO_MIN_ACTIVITY = 150 / 7  # WHO: at least 150 min of moderate activity per week for adults
AGE_BINS, AGE_LABELS = [0, 30, 40, 50, 200], ["Under 30", "30–39", "40–49", "50+"]
SLEEP_BINS, SLEEP_LABELS = [0, 7, 8, 24], ["Under 7 h", "7–8 h", "8 h or more"]
IMPORTANCE_LABELS = {"Gender": "Gender", "Age": "Age", "Sleep Duration": "Sleep duration",
                     "Physical Activity Level": "Physical activity", "Heart Rate": "Resting heart rate",
                     "Systolic BP": "Systolic BP", "Diastolic BP": "Diastolic BP"}


def stress_category(level):
    """Same bands as the dataset's integer labels: 3 = Low, 4-6 = Moderate, 7-8 = High."""
    return "Low" if level < 3.5 else "Moderate" if level < 6.5 else "High"


def parse_profile(form):
    """Validate form input. Returns (profile, errors); profile values are numbers or None."""
    errors, profile = [], {}
    gender = (form.get("gender") or "").strip()
    if gender not in GENDERS:
        errors.append("Please choose a gender option.")
    profile["gender"] = gender
    for name, f in FIELDS.items():
        raw = form.get(name)
        raw = "" if raw is None else str(raw).strip()  # not `or ""`: 0 minutes of activity is a real answer
        profile[name] = None
        if not raw:
            if f["required"]:
                errors.append(f"{f['label']} is required.")
            continue
        try:
            value = float(raw)
        except ValueError:
            errors.append(f"{f['label']} must be a number.")
            continue
        if not (math.isfinite(value) and f["min"] <= value <= f["max"]):
            errors.append(f"{f['label']} must be between {f['min']} and {f['max']} {f['unit']}.")
            continue
        profile[name] = round(value, 1) if f["step"] < 1 else int(round(value))
    systolic, diastolic = profile["systolic"], profile["diastolic"]
    if (systolic is None) != (diastolic is None) and not errors:
        errors.append("Enter both blood pressure numbers, or leave both blank.")
    elif systolic is not None and diastolic is not None and systolic <= diastolic:
        errors.append("Systolic (top) blood pressure must be higher than diastolic (bottom).")
    return profile, errors


def _bp_status(systolic, diastolic):
    """American Heart Association categories; the worse of the two numbers decides."""
    if systolic > 180 or diastolic > 120:
        return "critical", "Severely high"
    if systolic >= 140 or diastolic >= 90:
        return "critical", "High (stage 2)"
    if systolic >= 130 or diastolic >= 80:
        return "warning", "High (stage 1)"
    if systolic < 90 or diastolic < 60:
        return "warning", "Low"
    if systolic >= 120:
        return "warning", "Elevated"
    return "good", "Normal"


def _pct(value, lo, hi):
    return round(100 * (min(max(value, lo), hi) - lo) / (hi - lo), 1)


def _metric(label, value, unit, scale, band, healthy, status, status_label):
    lo, hi = scale
    return dict(label=label, value=value, unit=unit, healthy=healthy, status=status, status_label=status_label,
                marker=_pct(value, lo, hi), band_left=_pct(band[0], lo, hi),
                band_width=round(_pct(band[1], lo, hi) - _pct(band[0], lo, hi), 1))


class StressAnalyzer:
    def __init__(self, path=DATA_PATH):
        df = pd.read_csv(path)
        bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
        df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
        df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
        X, y = df[FEATURES], df["Stress Level"]

        self.accuracy = self._holdout_accuracy(X, y)
        self.model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
        self.ranges = {c: (X[c].min(), X[c].max()) for c in FEATURES}
        self.defaults = {c: int(X[c].median()) for c in ("Heart Rate", "Systolic BP", "Diastolic BP")}
        self.n = len(df)
        self.overall_mean = float(y.mean())
        self.age_groups = self._group_means(df, "Age", AGE_BINS, AGE_LABELS)
        self.sleep_groups = self._group_means(df, "Sleep Duration", SLEEP_BINS, SLEEP_LABELS)
        counts = y.map(stress_category).value_counts()
        importances = sorted(zip(FEATURES, self.model.feature_importances_), key=lambda p: -p[1])
        self.insights = dict(
            n=self.n, accuracy=self.accuracy, overall_mean=round(self.overall_mean, 1),
            distribution=[dict(label=c, count=int(counts.get(c, 0)), pct=round(100 * counts.get(c, 0) / self.n))
                          for c in ("Low", "Moderate", "High")],
            by_age=self.age_groups, by_sleep=self.sleep_groups,
            importance=[dict(label=IMPORTANCE_LABELS[f], value=f"{round(100 * v)}%", width=round(100 * v))
                        for f, v in importances],
        )
        log.info("Stress model trained on %d rows; grouped hold-out MAE %.2f, R² %.2f",
                 self.n, self.accuracy["mae"], self.accuracy["r2"])

    @staticmethod
    def _holdout_accuracy(X, y):
        """Hold out 20% of *distinct* rows: 268 of 374 rows are duplicates, so a plain split leaks."""
        groups = pd.util.hash_pandas_object(X, index=False)
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
        pred = RandomForestRegressor(n_estimators=100, random_state=42).fit(X.iloc[train], y.iloc[train]).predict(
            X.iloc[test])
        return dict(mae=round(mean_absolute_error(y.iloc[test], pred), 2), r2=round(r2_score(y.iloc[test], pred), 2),
                    n_test=len(test))

    @staticmethod
    def _group_means(df, column, bins, labels):
        groups = pd.cut(df[column], bins, right=False, labels=labels)
        stats = df.groupby(groups, observed=True)["Stress Level"].agg(["mean", "count"])
        means = [(label, round(float(row["mean"]), 1), int(row["count"])) for label, row in stats.iterrows()]
        return [dict(label=label, mean=m, n=n, value=m, width=m * 10) for label, m, n in means]  # width: % of 0-10 scale

    def analyze(self, p):
        estimated = []
        heart_rate = p["heart_rate"]
        if heart_rate is None:
            heart_rate = self.defaults["Heart Rate"]
            estimated.append("resting heart rate")
        systolic, diastolic = p["systolic"], p["diastolic"]
        if systolic is None:
            systolic, diastolic = self.defaults["Systolic BP"], self.defaults["Diastolic BP"]
            estimated.append("blood pressure")

        row = {"Age": p["age"], "Sleep Duration": p["sleep_duration"], "Physical Activity Level": p["activity"],
               "Heart Rate": heart_rate, "Systolic BP": systolic, "Diastolic BP": diastolic}
        genders = {"Male": [0], "Female": [1]}.get(p["gender"], [0, 1])  # the dataset has no other genders: average
        level = float(self.model.predict(pd.DataFrame([{**row, "Gender": g} for g in genders])[FEATURES]).mean())

        outside = []
        for name, f in FIELDS.items():
            lo, hi = self.ranges[f["column"]]
            if p[name] is not None and not lo <= p[name] <= hi:
                outside.append(f"{f['label'].lower()} ({p[name]} {f['unit']}; the data covers {lo:g}–{hi:g})")

        group = AGE_LABELS[next(i for i, edge in enumerate(AGE_BINS[1:]) if p["age"] < edge)]
        group_stats = next(g for g in self.age_groups if g["label"] == group)
        category = stress_category(level)
        return dict(level=round(level, 1), category=category, outside=outside, estimated=estimated,
                    age_group=group_stats, overall_mean=round(self.overall_mean, 1), n=self.n,
                    metrics=self._metrics(p), recommendations=self._recommendations(p, category))

    def _metrics(self, p):
        sleep, activity, hr = p["sleep_duration"], p["activity"], p["heart_rate"]
        rows = [
            _metric("Sleep", sleep, "h", (2, 14), (7, 9), "7–9 h",
                    *(("good", "In range") if 7 <= sleep <= 9 else ("warning", "Below range" if sleep < 7 else "Above range"))),
            _metric("Physical activity", activity, "min/day", (0, 120), (WHO_MIN_ACTIVITY, 120), "21+ min/day (WHO)",
                    *(("good", "Meets guideline") if activity >= WHO_MIN_ACTIVITY else ("warning", "Below guideline"))),
        ]
        if hr is not None:
            rows.append(_metric("Resting heart rate", hr, "bpm", (35, 150), (60, 100), "60–100 bpm",
                                *(("good", "In range") if 60 <= hr <= 100 else ("warning", "Outside range"))))
        if p["systolic"] is not None:
            status, label = _bp_status(p["systolic"], p["diastolic"])
            rows.append(_metric("Blood pressure (systolic)", p["systolic"], "mmHg", (70, 200), (90, 119.9),
                                "90–119 mmHg", status, label))
            rows.append(_metric("Blood pressure (diastolic)", p["diastolic"], "mmHg", (40, 130), (60, 79.9),
                                "60–79 mmHg", status, label))
        return rows

    def _recommendations(self, p, category):
        short = next(g for g in self.sleep_groups if g["label"] == SLEEP_LABELS[0])
        long_ = next(g for g in self.sleep_groups if g["label"] == SLEEP_LABELS[-1])
        recs = {
            "High": [("chat-heart", "Your estimated stress is high. Talking to someone helps: Tele-MANAS (14416) offers "
                                    "free, confidential counselling 24×7."),
                     ("wind", "Build a short daily wind-down: slow breathing, a walk, or writing down what's on your mind.")],
            "Moderate": [("calendar-check", "Your estimated stress is moderate. Steady sleep and activity routines "
                                            "bring stress down for most people.")],
            "Low": [("emoji-smile", "Your estimated stress is low. Keep doing what's working for you.")],
        }[category]
        sleep = p["sleep_duration"]
        if sleep < 7:
            recs.append(("moon-stars", f"You sleep less than the 7–9 hours recommended for adults. In this dataset, people "
                                       f"sleeping 8+ hours averaged {long_['mean']}/10 stress, versus {short['mean']} "
                                       f"for under 7 hours."))
        elif sleep > 9:
            recs.append(("moon-stars", "You sleep more than 9 hours. If that's new, or you still wake up tired, "
                                       "mention it to a doctor."))
        if p["activity"] < WHO_MIN_ACTIVITY:
            recs.append(("person-walking", "WHO recommends at least 150 minutes of moderate activity a week, about "
                                           "20–25 minutes a day. A brisk walk counts."))
        if p["heart_rate"] is not None and not 60 <= p["heart_rate"] <= 100:
            recs.append(("heart-pulse", "Your resting heart rate is outside the usual 60–100 bpm. If that's your "
                                        "normal reading, it's worth mentioning to a doctor."))
        if p["systolic"] is not None:
            status, label = _bp_status(p["systolic"], p["diastolic"])
            if label == "Severely high":
                recs.append(("exclamation-triangle", "Readings above 180/120 need prompt medical attention. With chest "
                                                     "pain, breathlessness, weakness or vision changes, call 112 now."))
            elif label == "Low":
                recs.append(("droplet", "Low readings can be normal for some people, but see a doctor if you feel "
                                        "dizzy or faint."))
            elif status != "good":
                recs.append(("droplet", f"Your blood pressure reading is {label.lower()}. One reading isn't a diagnosis: "
                                        "re-check after 5 minutes of rest, and see a doctor if it stays high."))
        return [dict(icon=i, text=t) for i, t in recs]

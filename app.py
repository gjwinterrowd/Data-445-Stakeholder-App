"""
Athlete Injury Risk Calculator
==============================
Interactive stakeholder application for the Machine Learning project.

Final model: soft-voting ensemble (Random Forest + MLP + Gradient Boosting +
Hist. Gradient Boosting), trained exactly as in the project notebook.

Run locally:   streamlit run app.py
Files needed in the same folder: app.py, injury.csv, requirements.txt

AI disclosure: the web-app code and UI layout in this file were generated with
the assistance of Claude (Anthropic) and then reviewed and adapted by the team.
The modeling pipeline mirrors the team's own notebook code.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "injury.csv"
MODEL_PATH = APP_DIR / "injury_model.joblib"

# The features exposed as main sliders (ordered by permutation importance in
# the project: recovery_score was by far the most important).
KEY_FEATURES = [
    "recovery_score",
    "fatigue_index",
    "stress_level",
    "sleep_quality",
    "hydration_level",
    "training_load",
    "training_intensity",
    "training_duration",
    "heart_rate",
]

LABELS = {
    "recovery_score": "Recovery score",
    "fatigue_index": "Fatigue index",
    "stress_level": "Stress level",
    "sleep_quality": "Sleep quality",
    "hydration_level": "Hydration level (%)",
    "training_load": "Training load",
    "training_intensity": "Training intensity (RPE)",
    "training_duration": "Training duration (min)",
    "heart_rate": "Heart rate (BPM)",
    "body_temperature": "Body temperature (°C)",
    "muscle_activity": "Muscle activity (µV)",
    "joint_angles": "Joint angles (°)",
    "gait_speed": "Gait speed (m/s)",
    "cadence": "Cadence (steps/min)",
    "step_count": "Step count",
    "jump_height": "Jump height (m)",
    "ground_reaction_force": "Ground reaction force (N)",
    "range_of_motion": "Range of motion (°)",
    "ambient_temperature": "Ambient temperature (°C)",
    "humidity": "Humidity (%)",
    "altitude": "Altitude (m)",
    "age": "Age (years)",
    "bmi": "BMI",
    "gender": "Gender",
    "sport_type": "Sport",
    "playing_surface": "Playing surface",
}

SURFACES = {0: "Grass", 1: "Turf", 2: "Indoor", 3: "Track", 4: "Other"}
GENDERS = {"Male": 0, "Female": 1}

# Cross-validation results from the project report (athlete-grouped 5-fold CV).
REPORTED_METRICS = pd.DataFrame(
    {
        "Model": [
            "Random Forest",
            "MLP",
            "Gradient Boosting",
            "Hist. Gradient Boosting",
            "Voting Ensemble (used here)",
        ],
        "Precision": [0.361, 0.389, 0.440, 0.396, 0.402],
        "Recall": [0.890, 0.850, 0.786, 0.884, 0.886],
        "F1": [0.514, 0.533, 0.564, 0.549, 0.553],
        "ROC-AUC": [0.886, 0.884, 0.899, 0.901, 0.903],
    }
)


# --------------------------------------------------------------------------
# Data + model (mirrors the notebook)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    """Load and clean the data exactly as in the notebook."""
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    df["gender"] = df["gender"].map(GENDERS)
    # 0 = healthy, 1 = low risk -> no injury; 2 = injured -> injury
    df["injury_occurred"] = df["injury_occurred"].map({0: 0, 1: 0, 2: 1})
    X = df.drop(columns=["injury_occurred", "session_id", "athlete_id"])
    y = df["injury_occurred"]
    return X, y


def build_model():
    """The final soft-voting ensemble, with the same settings as the notebook."""
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["playing_surface", "sport_type"],
            )
        ],
        remainder="passthrough",
    )

    rf_md = make_pipeline(
        preprocessor,
        RandomForestClassifier(
            n_estimators=1000, max_depth=10, random_state=42, n_jobs=-1
        ),
    )
    mlp_md = make_pipeline(
        preprocessor,
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(8, 8),
            activation="relu",
            solver="adam",
            max_iter=1000,
            batch_size=256,
            random_state=42,
        ),
    )
    gb_md = make_pipeline(
        preprocessor,
        GradientBoostingClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.1, random_state=42
        ),
    )
    hgb_md = make_pipeline(
        preprocessor,
        HistGradientBoostingClassifier(
            max_iter=1000, max_depth=4, learning_rate=0.1, random_state=42
        ),
    )
    return VotingClassifier(
        estimators=[("rf", rf_md), ("mlp", mlp_md), ("gb", gb_md), ("hgb", hgb_md)],
        voting="soft",
    )


@st.cache_resource(show_spinner=False)
def get_model(_X, _y):
    """Load the saved model if present; otherwise train on all data and save it."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass  # e.g. scikit-learn version mismatch -> retrain below
    model = build_model()
    model.fit(_X, _y)
    try:
        joblib.dump(model, MODEL_PATH, compress=3)
    except Exception:
        pass  # read-only file system: fine, we keep it in memory
    return model


def feature_summary(X):
    """Baselines (typical values) and slider ranges for every feature."""
    info = {}
    for col in X.columns:
        s = X[col]
        if col in ("sport_type", "playing_surface", "gender"):
            mode = s.mode().iloc[0]
            info[col] = {"typical": mode.item() if hasattr(mode, "item") else mode}
        else:
            is_int = pd.api.types.is_integer_dtype(s)
            info[col] = {
                "is_int": is_int,
                "min": s.min().item(),
                "max": s.max().item(),
                "typical": int(round(s.median())) if is_int else float(s.median()),
                "q": {p: float(s.quantile(p)) for p in (0.05, 0.10, 0.90, 0.95)},
            }
    return info


def predict_with_explanation(model, X_cols, row, typical):
    """
    Predict injury probability for one athlete-session and explain it.

    Explanation = 'what-if' analysis: for each feature, swap the athlete's value
    with the typical (median/mode) value and see how much the predicted risk
    changes. Positive = this feature's value raises risk vs. a typical athlete.
    """
    rows = [row]  # index 0: the athlete as entered
    rows.append(dict(typical))  # index 1: a fully typical athlete
    for col in X_cols:  # indexes 2..: one feature reset to typical
        r = dict(row)
        r[col] = typical[col]
        rows.append(r)
    batch = pd.DataFrame(rows)[list(X_cols)]
    probs = model.predict_proba(batch)[:, 1]
    p, p_typical = float(probs[0]), float(probs[1])
    contrib = pd.Series(p - probs[2:], index=list(X_cols))
    return p, p_typical, contrib


def plain_english_summary(p, threshold, base_rate, contrib, row, typical):
    flagged = p >= threshold
    lead = (
        f"**Flagged as elevated risk.** The model estimates a {p:.0%} injury "
        f"probability, about {p / base_rate:.1f}× the overall rate in the data "
        f"({base_rate:.0%})."
        if flagged
        else f"**Not flagged.** The model estimates a {p:.0%} injury probability, "
        f"about {p / base_rate:.1f}× the overall rate in the data ({base_rate:.0%})."
    )

    def describe(col):
        v, t = row[col], typical[col]
        if col == "playing_surface":
            return f"{LABELS[col].lower()} ({SURFACES.get(v, v)})"
        if col == "gender":
            return LABELS[col].lower()
        if col == "sport_type":
            return f"sport ({v})"
        if isinstance(v, (int, np.integer)) or isinstance(t, (int, np.integer)):
            return f"{LABELS[col].lower()} ({v} vs. typical {t})"
        return f"{LABELS[col].lower()} ({v:.1f} vs. typical {t:.1f})"

    up = contrib[contrib > 0.005].sort_values(ascending=False).head(3)
    down = contrib[contrib < -0.005].sort_values().head(3)
    parts = [lead]
    if len(up):
        parts.append("Main factors **raising** risk: " + "; ".join(describe(c) for c in up.index) + ".")
    if len(down):
        parts.append("Main factors **lowering** risk: " + "; ".join(describe(c) for c in down.index) + ".")
    if not len(up) and not len(down):
        parts.append("No single input moves the prediction much from a typical athlete.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Athlete Injury Risk Calculator", page_icon="🏃", layout="wide")

if not DATA_PATH.exists():
    st.error(f"Could not find `{DATA_PATH.name}` next to app.py. Add the data file and reload.")
    st.stop()

X, y = load_data()
info = feature_summary(X)
typical = {c: info[c]["typical"] for c in X.columns}
base_rate = float(y.mean())
threshold = base_rate  # same decision threshold used in the project

with st.spinner("Loading model (first run trains the ensemble and can take a few minutes)..."):
    model = get_model(X, y)


# ---- presets (set slider values through session state) -------------------
def q(col, p):
    v = info[col]["q"][p]
    return int(round(v)) if info[col]["is_int"] else float(v)


PRESETS = {
    "Typical athlete": {c: typical[c] for c in KEY_FEATURES},
    "Fatigued, under-recovered": {
        "recovery_score": q("recovery_score", 0.05),
        "sleep_quality": q("sleep_quality", 0.10),
        "stress_level": q("stress_level", 0.90),
        "fatigue_index": q("fatigue_index", 0.90),
        "training_load": q("training_load", 0.90),
        "training_intensity": q("training_intensity", 0.90),
        "training_duration": q("training_duration", 0.90),
    },
    "Well-rested, light session": {
        "recovery_score": q("recovery_score", 0.90),
        "sleep_quality": q("sleep_quality", 0.90),
        "stress_level": q("stress_level", 0.10),
        "fatigue_index": q("fatigue_index", 0.10),
        "training_load": q("training_load", 0.10),
        "training_intensity": q("training_intensity", 0.10),
        "training_duration": q("training_duration", 0.10),
    },
}

ALL_INPUT_COLS = list(X.columns)
for col in ALL_INPUT_COLS:  # initialise defaults once
    st.session_state.setdefault(f"in_{col}", typical[col])


def apply_preset(name):
    # Reset everything to typical, then apply the preset's changes.
    for col in ALL_INPUT_COLS:
        st.session_state[f"in_{col}"] = typical[col]
    for col, val in PRESETS[name].items():
        st.session_state[f"in_{col}"] = val


def slider_for(col, container):
    meta = info[col]
    lo, hi = meta["min"], meta["max"]
    if meta["is_int"]:
        return container.slider(LABELS[col], int(lo), int(hi), key=f"in_{col}")
    step = max(round((hi - lo) / 200, 3), 0.001)
    return container.slider(LABELS[col], float(lo), float(hi), step=step, format="%.1f", key=f"in_{col}")


# ---- sidebar: inputs ------------------------------------------------------
with st.sidebar:
    st.header("Athlete session inputs")
    st.caption("Load a scenario, then adjust the sliders.")
    for name in PRESETS:
        st.button(name, on_click=apply_preset, args=(name,))

    st.divider()
    st.subheader("Key features")
    row = {}
    for col in KEY_FEATURES:
        row[col] = slider_for(col, st)

    with st.expander("More inputs (default to typical values)"):
        for col in ALL_INPUT_COLS:
            if col in KEY_FEATURES:
                continue
            if col == "sport_type":
                options = sorted(X["sport_type"].unique())
                row[col] = st.selectbox(LABELS[col], options, key=f"in_{col}")
            elif col == "playing_surface":
                row[col] = st.selectbox(
                    LABELS[col], list(SURFACES), format_func=lambda k: SURFACES[k], key=f"in_{col}"
                )
            elif col == "gender":
                row[col] = st.selectbox(
                    LABELS[col], list(GENDERS.values()),
                    format_func=lambda k: "Male" if k == 0 else "Female", key=f"in_{col}",
                )
            else:
                row[col] = slider_for(col, st)

# ---- main panel -----------------------------------------------------------
st.title("🏃 Athlete Injury Risk Calculator")
st.caption(
    "Enter an athlete's wellness and training data to see the model's predicted "
    "injury risk and *why* it predicted it. A decision-support tool, not a diagnosis."
)

tab_calc, tab_about = st.tabs(["Risk calculator", "About the model"])

with tab_calc:
    p, p_typical, contrib = predict_with_explanation(model, ALL_INPUT_COLS, row, typical)
    flagged = p >= threshold

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted injury probability", f"{p:.1%}")
    m2.metric(
        "Typical athlete",
        f"{p_typical:.1%}",
        delta=f"{(p - p_typical) * 100:+.1f} pts",
        delta_color="inverse",
    )
    m3.metric("Screening result", "⚠️ Elevated risk" if flagged else "✅ Not flagged")

    st.progress(min(p, 1.0))
    st.caption(
        f"Athletes are flagged when predicted probability ≥ {threshold:.1%} "
        "(the overall injury rate in the data)."
    )

    if flagged:
        st.warning(plain_english_summary(p, threshold, base_rate, contrib, row, typical))
    else:
        st.success(plain_english_summary(p, threshold, base_rate, contrib, row, typical))

    st.subheader("Why did the model predict this?")
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
    top = top.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#d9534f" if v > 0 else "#2e8b57" for v in top.values]
    ax.barh([LABELS[c] for c in top.index], top.values * 100, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in predicted injury risk (percentage points)")
    ax.set_title("Impact of each input vs. a typical value")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Red bars push risk **up** and green bars push it **down**, compared with "
        "setting that one input to the dataset's typical (median) value. Inputs are "
        "correlated (e.g. sleep and recovery), so treat these as approximate guides."
    )

with tab_about:
    st.subheader("How the model works")
    st.markdown(
        f"""
- **Model:** soft-voting ensemble of Random Forest, MLP neural network, Gradient
  Boosting, and Histogram Gradient Boosting, trained on {len(X):,} complete
  training sessions (rows with missing values were removed).
- **Target:** injury (level 2) vs. no injury (levels 0 and 1); about {base_rate:.1%} of sessions are injuries.
- **Validation:** athlete-grouped, stratified 5-fold cross-validation, so no athlete appears in both training and test data.
- **Most influential inputs:** recovery score by a wide margin, followed by fatigue, stress, sleep quality, hydration, and training load.
        """
    )
    st.dataframe(REPORTED_METRICS.set_index("Model"))
    st.markdown(
        """
**Limitations**
- The decision threshold favors catching injuries (high recall) at the cost of
  many false alarms (precision ≈ 0.40).
- The model finds statistical associations, not causes, and has only been
  validated on this dataset, not on new athletes or over time.
- Unspecified inputs default to typical values, and combinations that rarely
  occur together in real data may produce less reliable predictions.
        """
    )
    st.caption(
        "Data: Multimodal Sports Injury Dataset (Kaggle). App code generated with "
        "assistance from Claude (Anthropic); modeling code by the project team."
    )

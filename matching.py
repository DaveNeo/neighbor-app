"""Compatibility scoring and the trainable matching model.

Two layers work together:

1. A rule-based score (0-100) built from lifestyle answers. It works from day
   one, with no data.
2. A logistic-regression model trained on real like/pass swipes. It learns
   which compatibility factors actually predict a "like". As swipes
   accumulate, its weight in the final score grows (up to 70%).
"""
import json

import numpy as np

# ---- Answer choices (shared by forms, validation and the seeder) ----------
GENDERS = [("female", "Woman"), ("male", "Man"), ("nonbinary", "Non-binary")]
PREF_GENDERS = [("any", "Any gender")] + GENDERS
HOUSING = [
    ("apartment", "Apartment"), ("house", "House"), ("condo", "Condo"),
    ("townhouse", "Townhouse"), ("basement", "Basement suite"),
    ("any", "Open to anything"),
]
PET_STATUS = [("have", "I have a pet"), ("want", "I want a pet"), ("none", "No pets for me")]
DRINKING = [(0, "Never"), (1, "Socially"), (2, "Regularly"), (3, "Heavily")]
SLEEP = [("early", "Early bird"), ("flexible", "Flexible"), ("night", "Night owl")]
CLEAN = [(1, "Very relaxed"), (2, "Relaxed"), (3, "Average"), (4, "Tidy"), (5, "Spotless")]
GUESTS = [(1, "Rarely"), (2, "Sometimes"), (3, "Often"), (4, "Very often"), (5, "Always hosting")]
NOISE = [(1, "Very quiet"), (2, "Quiet"), (3, "Average"), (4, "Lively"), (5, "Loud")]
YESNO = [(1, "Yes"), (0, "No")]

CHOICE_KEYS = {
    "gender": [v for v, _ in GENDERS],
    "pref_gender": [v for v, _ in PREF_GENDERS],
    "housing_type": [v for v, _ in HOUSING],
    "pet_status": [v for v, _ in PET_STATUS],
    "sleep": [v for v, _ in SLEEP],
}

# ---- Pair features ---------------------------------------------------------
FEATURES = [
    "cleanliness", "guests", "noise", "sleep", "drinking", "housing",
    "budget", "age", "pet_affinity", "smoke_conflict", "pet_conflict",
]

LABELS = {
    "cleanliness": "Similar cleanliness",
    "guests": "Similar guest habits",
    "noise": "Similar noise level",
    "sleep": "Compatible sleep schedules",
    "drinking": "Similar drinking habits",
    "housing": "Want the same type of place",
    "budget": "Similar budget",
    "age": "Close in age",
    "pet_affinity": "Same outlook on pets",
    "smoke_conflict": "Smoking conflict",
    "pet_conflict": "Pet conflict",
}

# Positive weights sum to 100; conflicts subtract points.
RULE_WEIGHTS = {
    "cleanliness": 20, "sleep": 16, "guests": 12, "noise": 12, "drinking": 12,
    "budget": 12, "housing": 10, "age": 4, "pet_affinity": 2,
}
PENALTIES = {"smoke_conflict": 30, "pet_conflict": 25}

MIN_SAMPLES = 40      # swipes needed before a model can be trained
MIN_PER_CLASS = 8     # at least this many likes and this many passes
MAX_MODEL_WEIGHT = 0.7
FULL_WEIGHT_AT = 500  # swipes at which the model reaches its max weight


def _sleep_sim(x, y):
    if x == y:
        return 1.0
    return 0.6 if "flexible" in (x, y) else 0.0


def pair_features(a, b):
    """Features describing how well profiles a and b fit together (symmetric)."""
    a_has_pet, b_has_pet = a["pet_status"] == "have", b["pet_status"] == "have"
    return {
        "cleanliness": 1 - abs(a["cleanliness"] - b["cleanliness"]) / 4,
        "guests": 1 - abs(a["guests"] - b["guests"]) / 4,
        "noise": 1 - abs(a["noise"] - b["noise"]) / 4,
        "sleep": _sleep_sim(a["sleep"], b["sleep"]),
        "drinking": 1 - abs(a["drinking"] - b["drinking"]) / 3,
        "housing": 1.0 if (a["housing_type"] == b["housing_type"]
                           or "any" in (a["housing_type"], b["housing_type"])) else 0.0,
        "budget": 1 - min(1.0, abs(a["budget"] - b["budget"]) / max(a["budget"], b["budget"], 1)),
        "age": 1 - min(1.0, abs(a["age"] - b["age"]) / 15),
        "pet_affinity": 1.0 if (a["pet_status"] != "none") == (b["pet_status"] != "none") else 0.0,
        "smoke_conflict": float((a["smoker"] and not b["smoking_ok"])
                                or (b["smoker"] and not a["smoking_ok"])),
        "pet_conflict": float((a_has_pet and not b["pets_ok"])
                              or (b_has_pet and not a["pets_ok"])),
    }


def vector(features):
    return [features[k] for k in FEATURES]


def rule_score(features):
    score = sum(w * features[k] for k, w in RULE_WEIGHTS.items())
    score -= sum(p * features[k] for k, p in PENALTIES.items())
    return max(0.0, min(100.0, score))


def explain(features):
    """Plain-language reasons for a match: (strengths, warnings)."""
    good = sorted(((features[k], k) for k in RULE_WEIGHTS if features[k] >= 0.8), reverse=True)
    strengths = [LABELS[k] for _, k in good[:4]]
    warnings = [LABELS[k] for k in PENALTIES if features[k]]
    return strengths, warnings


# ---- Eligibility (hard filters) -------------------------------------------
def _wants(a, b):
    return (a["pref_gender"] in ("any", b["gender"])
            and a["pref_age_min"] <= b["age"] <= a["pref_age_max"])


def eligible(a, b):
    """Same city, and each person fits the other's gender and age preferences."""
    if a["city"].strip().lower() != b["city"].strip().lower():
        return False
    return _wants(a, b) and _wants(b, a)


# ---- Model -----------------------------------------------------------------
def load_model(db):
    row = db.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return None
    features = json.loads(row["features"])
    if features != FEATURES:  # feature set changed since training: retrain needed
        return None
    return {
        "id": row["id"], "n_samples": row["n_samples"], "n_liked": row["n_liked"],
        "accuracy": row["accuracy"], "auc": row["auc"], "created_at": row["created_at"],
        "intercept": row["intercept"], "coefs": np.array(json.loads(row["coefs"])),
    }


def model_prob(model, features):
    z = model["intercept"] + float(np.dot(model["coefs"], vector(features)))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def model_weight(model):
    if not model:
        return 0.0
    return min(MAX_MODEL_WEIGHT, MAX_MODEL_WEIGHT * model["n_samples"] / FULL_WEIGHT_AT)


def final_score(features, model):
    rule = rule_score(features)
    w = model_weight(model)
    if w == 0:
        return rule
    return (1 - w) * rule + w * 100.0 * model_prob(model, features)


def training_samples(db):
    profiles = {r["user_id"]: dict(r) for r in db.execute("SELECT * FROM profiles")}
    X, y = [], []
    for s in db.execute("SELECT from_user, to_user, liked FROM swipes"):
        a, b = profiles.get(s["from_user"]), profiles.get(s["to_user"])
        if a and b:
            X.append(vector(pair_features(a, b)))
            y.append(int(s["liked"]))
    return np.array(X, dtype=float), np.array(y, dtype=int)


def train_model(db):
    """Fit logistic regression on swipe history and store it. Raises ValueError if too little data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    X, y = training_samples(db)
    n, liked = len(y), int(y.sum())
    if n < MIN_SAMPLES or liked < MIN_PER_CLASS or (n - liked) < MIN_PER_CLASS:
        raise ValueError(
            f"Not enough swipe data to train yet: {n} swipes ({liked} likes, {n - liked} passes). "
            f"Need at least {MIN_SAMPLES} swipes with {MIN_PER_CLASS}+ likes and {MIN_PER_CLASS}+ passes."
        )
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    folds = StratifiedKFold(n_splits=min(5, liked, n - liked), shuffle=True, random_state=0)
    proba = cross_val_predict(clf, X, y, cv=folds, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, proba))
    acc = float(accuracy_score(y, proba >= 0.5))
    clf.fit(X, y)
    db.execute(
        "INSERT INTO model_runs (n_samples, n_liked, accuracy, auc, intercept, coefs, features) "
        "VALUES (?,?,?,?,?,?,?)",
        (n, liked, acc, auc, float(clf.intercept_[0]), json.dumps(clf.coef_[0].tolist()),
         json.dumps(FEATURES)),
    )
    db.commit()
    return {"n_samples": n, "n_liked": liked, "accuracy": acc, "auc": auc}


# ---- Candidate ranking -----------------------------------------------------
def get_profile(db, user_id):
    row = db.execute("SELECT * FROM profiles WHERE user_id=?", (user_id,)).fetchone()
    return dict(row) if row else None


def ranked_candidates(db, user_id, limit=20):
    """Unseen, eligible people ranked by blended compatibility score (best first)."""
    me = get_profile(db, user_id)
    if not me:
        return []
    model = load_model(db)
    seen = {r[0] for r in db.execute("SELECT to_user FROM swipes WHERE from_user=?", (user_id,))}
    rows = db.execute(
        "SELECT p.*, u.name, u.is_demo FROM profiles p JOIN users u ON u.id = p.user_id "
        "WHERE u.is_active = 1 AND p.user_id != ?", (user_id,),
    ).fetchall()
    out = []
    for r in rows:
        other = dict(r)
        if other["user_id"] in seen or not eligible(me, other):
            continue
        f = pair_features(me, other)
        strengths, warnings = explain(f)
        other.update(score=round(final_score(f, model)), strengths=strengths, warnings=warnings)
        out.append(other)
    out.sort(key=lambda c: c["score"], reverse=True)
    return out[:limit]


def matches_for(db, user_id):
    """Mutual likes, best compatibility first."""
    me = get_profile(db, user_id)
    rows = db.execute(
        "SELECT u.name, u.email, u.is_demo, p.* FROM swipes s1 "
        "JOIN swipes s2 ON s2.from_user = s1.to_user AND s2.to_user = s1.from_user AND s2.liked = 1 "
        "JOIN users u ON u.id = s1.to_user JOIN profiles p ON p.user_id = u.id "
        "WHERE s1.from_user = ? AND s1.liked = 1 AND u.is_active = 1", (user_id,),
    ).fetchall()
    model = load_model(db)
    out = []
    for r in rows:
        other = dict(r)
        other["score"] = round(final_score(pair_features(me, other), model)) if me else 0
        out.append(other)
    out.sort(key=lambda c: c["score"], reverse=True)
    return out

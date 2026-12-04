"""Demo data: synthetic users and swipes so the model has something to learn from.

Demo swipes follow a hidden preference pattern (cleanliness and smoking matter
most) plus noise, which is deliberately different from the rule-based weights.
Demo users cannot log in and show a "Demo" badge. Admins can remove them anytime.
"""
import math
import random
import secrets

import matching as mt

FIRST = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Riley", "Casey", "Jamie", "Avery", "Quinn",
         "Drew", "Robin", "Skyler", "Parker", "Reese", "Blake", "Cameron", "Dana", "Emery", "Finley"]
BIOS = [
    "Looking for a calm, respectful place to call home.",
    "Work from home a few days a week and love cooking.",
    "Student who likes quiet evenings and weekend hikes.",
    "Easygoing, clean, and always up for board game night.",
    "New to the city and hoping to find good people to live with.",
    "Early mornings, strong coffee, and a tidy kitchen.",
]
NOISE_SD = 0.12


def _pick(rng, options, weights=None):
    return rng.choices(options, weights=weights, k=1)[0]


def random_profile(rng, city):
    pet = _pick(rng, ["have", "want", "none"], [2, 3, 5])
    smoker = int(rng.random() < 0.15)
    gender = _pick(rng, ["female", "male", "nonbinary"], [10, 10, 2])
    pref = "any" if rng.random() < 0.8 else _pick(rng, ["female", "male"])
    age = int(min(60, max(18, rng.triangular(19, 50, 25))))
    return {
        "age": age, "gender": gender, "city": city,
        "housing_type": _pick(rng, [v for v, _ in mt.HOUSING], [4, 3, 2, 2, 1, 2]),
        "budget": rng.randrange(500, 1900, 50),
        "pet_status": pet,
        "pets_ok": 1 if pet != "none" else int(rng.random() < 0.6),
        "smoker": smoker,
        "smoking_ok": 1 if smoker else int(rng.random() < 0.3),
        "drinking": _pick(rng, [0, 1, 2, 3], [2, 5, 2, 1]),
        "cleanliness": rng.randint(1, 5),
        "sleep": _pick(rng, ["early", "flexible", "night"], [3, 4, 3]),
        "guests": rng.randint(1, 5),
        "noise": rng.randint(1, 5),
        "bio": rng.choice(BIOS),
        "pref_gender": pref,
        "pref_age_min": max(18, age - rng.randint(5, 12)),
        "pref_age_max": age + rng.randint(8, 20),
    }


def _hidden_like_probability(f, rng):
    affinity = (0.35 * f["cleanliness"] + 0.15 * f["noise"] + 0.15 * f["guests"]
                + 0.10 * f["sleep"] + 0.10 * f["budget"] + 0.10 * f["housing"]
                + 0.05 * f["drinking"] - 0.6 * f["smoke_conflict"] - 0.5 * f["pet_conflict"])
    affinity += rng.gauss(0, NOISE_SD)
    return 1 / (1 + math.exp(-(affinity - 0.6) * 9))


def seed_demo(db, n=60, city="Halifax", swipes_per_user=25, seed=None):
    """Create n demo users in a city plus synthetic swipes among them. Returns counts."""
    rng = random.Random(seed)
    ids = []
    for _ in range(n):
        name = f"{rng.choice(FIRST)} (demo)"
        email = f"demo-{secrets.token_hex(5)}@demo.invalid"
        cur = db.execute(
            "INSERT INTO users (email, password_hash, name, is_demo) VALUES (?, '!', ?, 1)",
            (email, name),
        )
        p = random_profile(rng, city)
        db.execute(
            "INSERT INTO profiles (user_id, age, gender, city, housing_type, budget, pet_status, pets_ok, "
            "smoker, smoking_ok, drinking, cleanliness, sleep, guests, noise, bio, pref_gender, "
            "pref_age_min, pref_age_max) VALUES (:user_id, :age, :gender, :city, :housing_type, :budget, "
            ":pet_status, :pets_ok, :smoker, :smoking_ok, :drinking, :cleanliness, :sleep, :guests, :noise, "
            ":bio, :pref_gender, :pref_age_min, :pref_age_max)",
            {**p, "user_id": cur.lastrowid},
        )
        ids.append(cur.lastrowid)
    profiles = {i: mt.get_profile(db, i) for i in ids}
    swipes = 0
    for uid in ids:
        pool = [o for o in ids if o != uid and mt.eligible(profiles[uid], profiles[o])]
        for other in rng.sample(pool, min(swipes_per_user, len(pool))):
            f = mt.pair_features(profiles[uid], profiles[other])
            liked = int(rng.random() < _hidden_like_probability(f, rng))
            db.execute("INSERT OR IGNORE INTO swipes (from_user, to_user, liked) VALUES (?,?,?)",
                       (uid, other, liked))
            swipes += 1
    db.commit()
    return {"users": len(ids), "swipes": swipes}


def clear_demo(db):
    n = db.execute("SELECT COUNT(*) FROM users WHERE is_demo = 1").fetchone()[0]
    db.execute("DELETE FROM users WHERE is_demo = 1")
    db.commit()
    return n

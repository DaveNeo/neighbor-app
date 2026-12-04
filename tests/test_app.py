import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
import db as dbm  # noqa: E402
import matching as mt  # noqa: E402
import seed  # noqa: E402

PROFILE = {
    "age": "27", "gender": "female", "city": "Halifax", "housing_type": "apartment", "budget": "1000",
    "pet_status": "none", "pets_ok": "1", "smoker": "0", "smoking_ok": "0", "drinking": "1",
    "cleanliness": "4", "sleep": "early", "guests": "2", "noise": "2", "bio": "Hi",
    "pref_gender": "any", "pref_age_min": "18", "pref_age_max": "60",
}


@pytest.fixture()
def app(tmp_path):
    return app_module.create_app({"DATABASE": str(tmp_path / "t.sqlite3"), "SECRET_KEY": "test", "TESTING": True})


def token(client, path="/login"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def signup(client, email, name="Test", pw="password123"):
    t = token(client, "/signup")
    return client.post("/signup", data={"csrf_token": t, "name": name, "email": email,
                                        "password": pw, "confirm": pw}, follow_redirects=True)


def save_profile(client, **over):
    t = token(client, "/profile")
    return client.post("/profile", data={"csrf_token": t, **{**PROFILE, **over}}, follow_redirects=True)


def test_signup_login_logout(app):
    c = app.test_client()
    assert b"Welcome to Neighbor" in signup(c, "a@example.com").data
    t = token(c, "/profile")
    c.post("/logout", data={"csrf_token": t})
    assert c.get("/profile").status_code == 302  # redirected to login
    t = token(c, "/login")
    bad = c.post("/login", data={"csrf_token": t, "email": "a@example.com", "password": "wrong"})
    assert bad.status_code == 401
    ok = c.post("/login", data={"csrf_token": token(c, "/login"), "email": "a@example.com", "password": "password123"})
    assert ok.status_code == 302


def test_csrf_required(app):
    c = app.test_client()
    assert c.post("/login", data={"email": "a@b.co", "password": "x"}).status_code == 400


def test_duplicate_and_weak_signup(app):
    c = app.test_client()
    signup(c, "dup@example.com")
    c2 = app.test_client()
    assert signup(c2, "dup@example.com").status_code == 400 or b"already exists" in signup(c2, "dup@example.com").data
    assert b"8 to 128" in signup(app.test_client(), "x@example.com", pw="short").data


def test_profile_validation(app):
    c = app.test_client()
    signup(c, "p@example.com")
    r = save_profile(c, age="5")
    assert r.status_code == 400 and b"Age must be" in r.data
    assert b"Profile saved" in save_profile(c).data


def test_non_admin_blocked_from_admin(app):
    c = app.test_client()
    signup(c, "u@example.com")
    for path in ("/admin", "/admin/users", "/admin/model"):
        assert c.get(path).status_code == 403


def test_swipe_and_mutual_match(app):
    a, b = app.test_client(), app.test_client()
    signup(a, "a@example.com", "Ann")
    save_profile(a)
    signup(b, "b@example.com", "Bea")
    save_profile(b, age="29")
    # Ann likes Bea
    html = a.get("/discover").get_data(as_text=True)
    assert "Bea" in html
    to = re.search(r'name="to_user" value="(\d+)"', html).group(1)
    a.post("/swipe", data={"csrf_token": token(a, "/discover"), "to_user": to, "action": "like"})
    assert b"No matches yet" in a.get("/matches").data
    # Bea likes Ann -> match
    html = b.get("/discover").get_data(as_text=True)
    to = re.search(r'name="to_user" value="(\d+)"', html).group(1)
    r = b.post("/swipe", data={"csrf_token": token(b, "/discover"), "to_user": to, "action": "like"},
               follow_redirects=True)
    assert b"It&#39;s a match" in r.data
    assert b"b@example.com" in a.get("/matches").data  # Ann sees Bea's contact
    assert b"a@example.com" in b.get("/matches").data  # and vice versa


def test_eligibility_filters():
    base = {"city": "Halifax", "gender": "female", "age": 25, "pref_gender": "any",
            "pref_age_min": 18, "pref_age_max": 40}
    other = {**base, "gender": "male", "age": 30}
    assert mt.eligible(base, other)
    assert not mt.eligible({**base, "pref_gender": "female"}, other)
    assert not mt.eligible(base, {**other, "age": 50})
    assert not mt.eligible(base, {**other, "city": "Toronto"})


def test_conflicts_lower_score():
    a = {"cleanliness": 3, "guests": 3, "noise": 3, "sleep": "flexible", "drinking": 1, "housing_type": "house",
         "budget": 1000, "age": 25, "pet_status": "none", "pets_ok": 0, "smoker": 0, "smoking_ok": 0}
    friendly = {**a}
    smoker = {**a, "smoker": 1}
    pet = {**a, "pet_status": "have"}
    base = mt.rule_score(mt.pair_features(a, friendly))
    assert mt.rule_score(mt.pair_features(a, smoker)) < base - 20
    assert mt.rule_score(mt.pair_features(a, pet)) < base - 15


def test_train_requires_data_then_learns(tmp_path):
    path = str(tmp_path / "m.sqlite3")
    dbm.init_db(path)
    conn = dbm.connect(path)
    with pytest.raises(ValueError):
        mt.train_model(conn)
    seed.seed_demo(conn, n=60, city="Halifax", seed=1)
    result = mt.train_model(conn)
    assert result["n_samples"] > 500 and result["auc"] > 0.7
    model = mt.load_model(conn)
    coef = dict(zip(mt.FEATURES, model["coefs"]))
    assert coef["smoke_conflict"] < 0 and coef["cleanliness"] > 0  # recovers the hidden preference pattern
    assert seed.clear_demo(conn) == 60
    assert conn.execute("SELECT COUNT(*) FROM swipes").fetchone()[0] == 0


def test_admin_flow(app, monkeypatch):
    conn = dbm.connect(app.config["DATABASE"])
    app_module.ensure_admin(conn, "boss@example.com", "adminpass1")
    conn.close()
    c = app.test_client()
    r = c.post("/login", data={"csrf_token": token(c, "/login"), "email": "boss@example.com",
                               "password": "adminpass1"}, follow_redirects=True)
    assert b"Admin dashboard" in r.data
    r = c.post("/admin/demo/seed", data={"csrf_token": token(c, "/admin/model"), "city": "Halifax", "count": "40"},
               follow_redirects=True)
    assert b"demo users" in r.data
    r = c.post("/admin/model/train", data={"csrf_token": token(c, "/admin/model")}, follow_redirects=True)
    assert b"Model trained" in r.data
    assert b"Learned weight" in c.get("/admin/model").data
    assert b"demo-" in c.get("/admin/users").data


def test_demo_users_cannot_login(app):
    conn = dbm.connect(app.config["DATABASE"])
    seed.seed_demo(conn, n=10, city="Halifax", seed=2)
    email = conn.execute("SELECT email FROM users WHERE is_demo=1 LIMIT 1").fetchone()[0]
    conn.close()
    c = app.test_client()
    r = c.post("/login", data={"csrf_token": token(c, "/login"), "email": email, "password": "!"})
    assert r.status_code == 401

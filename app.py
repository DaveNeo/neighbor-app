"""Neighbor: roommate matching web app (Flask + SQLite)."""
import os
import re
import secrets
import time
from collections import defaultdict
from functools import wraps

import click
from flask import (Flask, abort, flash, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import db as dbm
import matching as mt
import seed as seedmod

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_FAILS, LOCK_SECONDS = 5, 600
_failures = defaultdict(list)  # (ip, email) -> timestamps of recent failed logins


def _persisted_secret(instance_path):
    """Use SECRET_KEY from the environment, else generate one and keep it on disk."""
    path = os.path.join(instance_path, "secret_key")
    if os.path.exists(path):
        with open(path) as fh:
            return fh.read().strip()
    key = secrets.token_hex(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(key)
    return key


def _check_password(stored, password):
    return not stored.startswith("!") and check_password_hash(stored, password)


def ensure_admin(conn, email, password, name="Admin"):
    row = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if row:
        conn.execute("UPDATE users SET is_admin = 1, is_active = 1 WHERE id = ?", (row["id"],))
    else:
        conn.execute(
            "INSERT INTO users (email, password_hash, name, is_admin) VALUES (?,?,?,1)",
            (email.lower(), generate_password_hash(password), name),
        )
    conn.commit()


def _int(value, lo, hi):
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if lo <= n <= hi else None


def parse_profile(form):
    """Validate the profile form. Returns (values, errors)."""
    errors = []
    v = {}

    def num(key, lo, hi, label):
        v[key] = _int(form.get(key), lo, hi)
        if v[key] is None:
            errors.append(f"{label} must be a number between {lo} and {hi}.")

    def choice(key, label):
        v[key] = form.get(key, "")
        if v[key] not in mt.CHOICE_KEYS[key]:
            errors.append(f"Please choose a valid option for {label}.")

    num("age", 18, 100, "Age")
    num("budget", 0, 20000, "Budget")
    num("drinking", 0, 3, "Drinking")
    num("cleanliness", 1, 5, "Cleanliness")
    num("guests", 1, 5, "Guests")
    num("noise", 1, 5, "Noise level")
    num("pref_age_min", 18, 100, "Minimum age")
    num("pref_age_max", 18, 100, "Maximum age")
    for key in ("pets_ok", "smoker", "smoking_ok"):
        v[key] = _int(form.get(key), 0, 1)
        if v[key] is None:
            errors.append("Please answer all yes/no questions.")
    choice("gender", "gender")
    choice("pref_gender", "gender preference")
    choice("housing_type", "type of place")
    choice("pet_status", "pets")
    choice("sleep", "sleep schedule")
    v["city"] = form.get("city", "").strip()
    if not 1 <= len(v["city"]) <= 60:
        errors.append("City is required (60 characters max).")
    v["bio"] = form.get("bio", "").strip()
    if len(v["bio"]) > 500:
        errors.append("Bio must be 500 characters or fewer.")
    if v.get("pref_age_min") and v.get("pref_age_max") and v["pref_age_min"] > v["pref_age_max"]:
        errors.append("Minimum preferred age cannot be above the maximum.")
    return v, errors


def create_app(config=None):
    app = Flask(__name__, instance_relative_config=True)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.update(
        DATABASE=os.environ.get("DATABASE_PATH", os.path.join(app.instance_path, "neighbor.sqlite3")),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE") == "1",
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    if config:
        app.config.update(config)
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or _persisted_secret(app.instance_path)
    if os.environ.get("TRUST_PROXY") == "1":  # running behind Render/Fly/nginx
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    os.makedirs(os.path.dirname(os.path.abspath(app.config["DATABASE"])), exist_ok=True)
    dbm.init_db(app.config["DATABASE"])
    admin_email, admin_pw = os.environ.get("ADMIN_EMAIL"), os.environ.get("ADMIN_PASSWORD")
    if admin_email and admin_pw:
        conn = dbm.connect(app.config["DATABASE"])
        ensure_admin(conn, admin_email.strip().lower(), admin_pw)
        conn.close()

    # ---- request plumbing ---------------------------------------------------
    def get_db():
        if "db" not in g:
            g.db = dbm.connect(app.config["DATABASE"])
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    @app.before_request
    def load_user_and_check_csrf():
        g.user = None
        uid = session.get("uid")
        if uid:
            row = get_db().execute("SELECT * FROM users WHERE id = ? AND is_active = 1", (uid,)).fetchone()
            if row:
                g.user = row
            else:
                session.clear()
        if request.method == "POST":
            sent, expected = request.form.get("csrf_token", ""), session.get("csrf", "")
            if not expected or not secrets.compare_digest(sent, expected):
                abort(400)

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'none'; frame-ancestors 'none'")
        if request.endpoint != "static":
            resp.headers["Cache-Control"] = "no-store"
        return resp

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    # A Jinja global (not a context variable) so imported macros can call it too.
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.context_processor
    def inject_helpers():
        return {"mt": mt}

    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                return redirect(url_for("login"))
            return view(*a, **kw)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                return redirect(url_for("login"))
            if not g.user["is_admin"]:
                abort(403)
            return view(*a, **kw)
        return wrapped

    # ---- public + auth routes -------------------------------------------------
    @app.route("/")
    def index():
        if g.user:
            return redirect(url_for("admin_dashboard" if g.user["is_admin"] else "discover"))
        return render_template("index.html")

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if g.user:
            return redirect(url_for("index"))
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            errors = []
            if not 1 <= len(name) <= 60:
                errors.append("Please enter your name (60 characters max).")
            if not EMAIL_RE.match(email) or len(email) > 254:
                errors.append("Please enter a valid email address.")
            if not 8 <= len(pw) <= 128:
                errors.append("Password must be 8 to 128 characters.")
            if pw != pw2:
                errors.append("Passwords do not match.")
            if not errors and get_db().execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                errors.append("An account with that email already exists.")
            if errors:
                for e in errors:
                    flash(e, "error")
                return render_template("signup.html", name=name, email=email), 400
            cur = get_db().execute(
                "INSERT INTO users (email, password_hash, name) VALUES (?,?,?)",
                (email, generate_password_hash(pw), name))
            get_db().commit()
            session.clear()
            session["uid"] = cur.lastrowid
            flash("Welcome to Neighbor! Tell us about yourself so we can find good matches.", "ok")
            return redirect(url_for("profile"))
        return render_template("signup.html", name="", email="")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("index"))
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            key, now = (request.remote_addr, email), time.time()
            _failures[key] = [t for t in _failures[key] if now - t < LOCK_SECONDS]
            if len(_failures[key]) >= MAX_FAILS:
                flash("Too many failed attempts. Please try again in a few minutes.", "error")
                return render_template("login.html", email=email), 429
            row = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if row and row["is_active"] and _check_password(row["password_hash"], password):
                _failures.pop(key, None)
                session.clear()
                session["uid"] = row["id"]
                return redirect(url_for("index"))
            _failures[key].append(now)
            flash("Incorrect email or password.", "error")
            return render_template("login.html", email=email), 401
        return render_template("login.html", email="")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("index"))

    # ---- user routes ----------------------------------------------------------
    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        db = get_db()
        existing = mt.get_profile(db, g.user["id"])
        if request.method == "POST":
            values, errors = parse_profile(request.form)
            if errors:
                for e in dict.fromkeys(errors):
                    flash(e, "error")
                return render_template("profile.html", p={**values, **{k: request.form.get(k, "") for k in values}},
                                       is_new=existing is None), 400
            db.execute(
                "INSERT INTO profiles (user_id, age, gender, city, housing_type, budget, pet_status, pets_ok, "
                "smoker, smoking_ok, drinking, cleanliness, sleep, guests, noise, bio, pref_gender, "
                "pref_age_min, pref_age_max) VALUES (:user_id, :age, :gender, :city, :housing_type, :budget, "
                ":pet_status, :pets_ok, :smoker, :smoking_ok, :drinking, :cleanliness, :sleep, :guests, :noise, "
                ":bio, :pref_gender, :pref_age_min, :pref_age_max) "
                "ON CONFLICT(user_id) DO UPDATE SET age=excluded.age, gender=excluded.gender, city=excluded.city, "
                "housing_type=excluded.housing_type, budget=excluded.budget, pet_status=excluded.pet_status, "
                "pets_ok=excluded.pets_ok, smoker=excluded.smoker, smoking_ok=excluded.smoking_ok, "
                "drinking=excluded.drinking, cleanliness=excluded.cleanliness, sleep=excluded.sleep, "
                "guests=excluded.guests, noise=excluded.noise, bio=excluded.bio, pref_gender=excluded.pref_gender, "
                "pref_age_min=excluded.pref_age_min, pref_age_max=excluded.pref_age_max, "
                "updated_at=datetime('now')",
                {**values, "user_id": g.user["id"]})
            db.commit()
            flash("Profile saved.", "ok")
            return redirect(url_for("discover"))
        defaults = {"age": "", "gender": "female", "city": "", "housing_type": "apartment", "budget": 1000,
                    "pet_status": "none", "pets_ok": 1, "smoker": 0, "smoking_ok": 0, "drinking": 1,
                    "cleanliness": 3, "sleep": "flexible", "guests": 2, "noise": 3, "bio": "",
                    "pref_gender": "any", "pref_age_min": 18, "pref_age_max": 99}
        return render_template("profile.html", p=existing or defaults, is_new=existing is None)

    @app.route("/discover")
    @login_required
    def discover():
        db = get_db()
        if g.user["is_admin"] and not mt.get_profile(db, g.user["id"]):
            return redirect(url_for("admin_dashboard"))
        if not mt.get_profile(db, g.user["id"]):
            flash("Complete your profile first so we can match you.", "error")
            return redirect(url_for("profile"))
        cands = mt.ranked_candidates(db, g.user["id"], limit=50)
        return render_template("discover.html", cand=cands[0] if cands else None, remaining=max(0, len(cands) - 1))

    @app.post("/swipe")
    @login_required
    def swipe():
        db = get_db()
        to_id, action = _int(request.form.get("to_user"), 1, 2**31), request.form.get("action")
        if action not in ("like", "pass") or to_id is None or to_id == g.user["id"]:
            abort(400)
        target = db.execute("SELECT name FROM users WHERE id = ? AND is_active = 1", (to_id,)).fetchone()
        if not target:
            abort(400)
        liked = int(action == "like")
        db.execute("INSERT OR IGNORE INTO swipes (from_user, to_user, liked) VALUES (?,?,?)",
                   (g.user["id"], to_id, liked))
        db.commit()
        if liked and db.execute(
                "SELECT 1 FROM swipes WHERE from_user = ? AND to_user = ? AND liked = 1",
                (to_id, g.user["id"])).fetchone():
            flash(f"It's a match! You and {target['name']} both liked each other.", "ok")
        return redirect(url_for("discover"))

    @app.route("/matches")
    @login_required
    def matches():
        return render_template("matches.html", matches=mt.matches_for(get_db(), g.user["id"]))

    @app.post("/account/delete")
    @login_required
    def delete_account():
        if g.user["is_admin"]:
            flash("Admins cannot delete their own account here.", "error")
            return redirect(url_for("profile"))
        get_db().execute("DELETE FROM users WHERE id = ?", (g.user["id"],))
        get_db().commit()
        session.clear()
        flash("Your account and data have been deleted.", "ok")
        return redirect(url_for("index"))

    # ---- admin routes ---------------------------------------------------------
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        db = get_db()
        one = lambda sql: db.execute(sql).fetchone()[0]  # noqa: E731
        stats = {
            "users": one("SELECT COUNT(*) FROM users WHERE is_demo = 0"),
            "demo": one("SELECT COUNT(*) FROM users WHERE is_demo = 1"),
            "profiles": one("SELECT COUNT(*) FROM profiles p JOIN users u ON u.id=p.user_id WHERE u.is_demo=0"),
            "swipes": one("SELECT COUNT(*) FROM swipes"),
            "likes": one("SELECT COUNT(*) FROM swipes WHERE liked = 1"),
            "matches": one("SELECT COUNT(*) FROM swipes a JOIN swipes b ON b.from_user=a.to_user "
                           "AND b.to_user=a.from_user AND b.liked=1 WHERE a.liked=1 AND a.from_user < a.to_user"),
        }
        return render_template("admin_dashboard.html", stats=stats, model=mt.load_model(db))

    @app.route("/admin/users")
    @admin_required
    def admin_users():
        q = request.args.get("q", "").strip()[:80]
        like = f"%{q}%"
        rows = get_db().execute(
            "SELECT u.*, (p.user_id IS NOT NULL) AS has_profile, "
            "(SELECT COUNT(*) FROM swipes s WHERE s.from_user = u.id) AS swipe_count "
            "FROM users u LEFT JOIN profiles p ON p.user_id = u.id "
            "WHERE u.name LIKE ? OR u.email LIKE ? ORDER BY u.id DESC LIMIT 200", (like, like)).fetchall()
        return render_template("admin_users.html", users=rows, q=q)

    @app.post("/admin/users/<int:uid>/<action>")
    @admin_required
    def admin_user_action(uid, action):
        db = get_db()
        target = db.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        if not target or action not in ("toggle-active", "toggle-admin", "delete"):
            abort(404)
        if uid == g.user["id"]:
            flash("You cannot change your own account from here.", "error")
        elif action == "toggle-active":
            db.execute("UPDATE users SET is_active = 1 - is_active WHERE id = ?", (uid,))
            flash(f"{target['name']} is now {'suspended' if target['is_active'] else 'active'}.", "ok")
        elif action == "toggle-admin":
            db.execute("UPDATE users SET is_admin = 1 - is_admin WHERE id = ?", (uid,))
            flash(f"Admin access {'removed from' if target['is_admin'] else 'granted to'} {target['name']}.", "ok")
        else:
            db.execute("DELETE FROM users WHERE id = ?", (uid,))
            flash(f"Deleted {target['name']} and their data.", "ok")
        db.commit()
        return redirect(request.referrer if request.referrer and request.host in request.referrer
                        else url_for("admin_users"))

    @app.route("/admin/model")
    @admin_required
    def admin_model():
        db = get_db()
        model = mt.load_model(db)
        runs = db.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT 10").fetchall()
        n = db.execute("SELECT COUNT(*) FROM swipes").fetchone()[0]
        weights = None
        if model:
            weights = [(mt.LABELS[f], mt.RULE_WEIGHTS.get(f) or -mt.PENALTIES.get(f, 0), float(c))
                       for f, c in zip(mt.FEATURES, model["coefs"])]
        return render_template("admin_model.html", model=model, runs=runs, swipes=n, weights=weights,
                               blend=round(mt.model_weight(model) * 100))

    @app.post("/admin/model/train")
    @admin_required
    def admin_train():
        try:
            r = mt.train_model(get_db())
            flash(f"Model trained on {r['n_samples']} swipes (cross-validated AUC {r['auc']:.2f}, "
                  f"accuracy {r['accuracy']:.0%}).", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return redirect(url_for("admin_model"))

    @app.post("/admin/demo/seed")
    @admin_required
    def admin_seed():
        n = _int(request.form.get("count"), 10, 200)
        city = request.form.get("city", "").strip()[:60]
        if n is None or not city:
            flash("Enter a city and a user count between 10 and 200.", "error")
        else:
            r = seedmod.seed_demo(get_db(), n=n, city=city)
            flash(f"Created {r['users']} demo users and {r['swipes']} demo swipes in {city}.", "ok")
        return redirect(url_for("admin_model"))

    @app.post("/admin/demo/clear")
    @admin_required
    def admin_clear_demo():
        flash(f"Removed {seedmod.clear_demo(get_db())} demo users and their swipes.", "ok")
        return redirect(url_for("admin_model"))

    # ---- errors + CLI ---------------------------------------------------------
    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def error_page(err):
        msgs = {400: "That request could not be completed. Please go back and try again.",
                403: "You do not have access to this page.", 404: "Page not found.",
                413: "That request was too large."}
        return render_template("error.html", code=err.code, message=msgs.get(err.code, "Error")), err.code

    @app.cli.command("create-admin")
    @click.argument("email")
    @click.password_option()
    def create_admin(email, password):
        """Create (or promote) an admin account."""
        conn = dbm.connect(app.config["DATABASE"])
        ensure_admin(conn, email.strip().lower(), password)
        conn.close()
        click.echo(f"Admin ready: {email}")

    return app


app = create_app()

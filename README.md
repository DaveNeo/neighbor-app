# Neighbor: roommate matching

A Flask + SQLite web app that matches potential roommates by compatibility, with sign up, login, an admin area, and a matching model trained on users' like/pass swipes.

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ADMIN_EMAIL=you@example.com ADMIN_PASSWORD='a-strong-password'
flask --app app run --debug        # http://127.0.0.1:5000
```

Log in with the admin account, open **Model**, click **Generate demo data**, then **Train model now**. Sign up a normal user in another browser window to try the swipe flow.

Run the tests with `python -m pytest tests`.

## What's in it

- **Sign up / log in / log out**: hashed passwords, CSRF protection on every form, login throttling, secure session cookies.
- **Profile questionnaire**: city, age, gender, type of place wanted, budget, pets (have / want / none, and okay with a roommate's pets), smoking (and okay with a smoker), drinking, cleanliness, sleep schedule, guests, noise, plus who they'd live with (gender and age range).
- **Discover**: one person at a time, best compatibility first, with a score and plain-language reasons. Like or Pass, like Tinder. A mutual like is a match, and only then are emails shared.
- **Admin** (`/admin`): stats, user list (search, suspend, promote, delete), model page (train, history, learned weights), demo-data generator.
- **Account deletion** for users.

## How matching works

1. **Hard filters**: same city, and both people fit each other's gender and age preferences.
2. **Rule-based score (0-100)**: weighted similarity on cleanliness, sleep, guests, noise, drinking, budget, housing type, age and pet outlook, with penalties for smoking and pet conflicts. Works from day one.
3. **Learned model**: every like/pass is a training example. Logistic regression learns which factors predict a like (cross-validated AUC and accuracy are shown on the Model page). The final score blends rule and model; the model's share grows with data, up to 70% at 500+ swipes.

Retrain from the admin Model page whenever enough new swipes have arrived. Weights are stored in the database as plain numbers (no pickled files).

## Put it online

The app is ready for any host that runs Python or Docker. On **Render**, **Railway** or **Fly.io**:

1. Push this folder to a GitHub repo.
2. Create a web service from the repo. Build: `pip install -r requirements.txt`. Start: `gunicorn app:app --workers 1 --threads 4`. (The included `Procfile` and `Dockerfile` do this.)
3. Set the environment variables from `.env.example`: `SECRET_KEY`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, `COOKIE_SECURE=1`, `TRUST_PROXY=1`, `DATABASE_PATH`.
4. **Attach a persistent disk** and point `DATABASE_PATH` at it (for example `/data/neighbor.sqlite3`). Without one, the SQLite file is wiped on every deploy.
5. Visit your URL, log in with the admin email and password, and **delete the demo data before real users arrive**.

Keep it at **one worker** (SQLite and the login throttle are per-process). To scale beyond that, move to Postgres and a shared rate limiter.

## Before launching to real people

- Roommate matching involves safety and privacy. Consider email verification, reporting/blocking, and in-app chat so emails aren't exchanged directly.
- Add a privacy policy and terms; the app stores personal data (age, gender, lifestyle, email).
- Check fair-housing and anti-discrimination rules for your region. The gender and age preferences here are for roommate matching, and rules differ by country and by shared-living situation.
- The model learns from what users click, so it can pick up their biases. Review the learned weights on the Model page periodically.

## Files

`app.py` routes and auth · `matching.py` features, scoring, model · `seed.py` demo data · `db.py` schema · `templates/` and `static/` UI · `tests/` test suite

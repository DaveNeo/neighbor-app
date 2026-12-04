"""SQLite helpers and schema for Neighbor."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    name          TEXT NOT NULL,
    is_admin      INTEGER NOT NULL DEFAULT 0,
    is_active     INTEGER NOT NULL DEFAULT 1,
    is_demo       INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS profiles (
    user_id      INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    age          INTEGER NOT NULL,
    gender       TEXT NOT NULL,
    city         TEXT NOT NULL,
    housing_type TEXT NOT NULL,
    budget       INTEGER NOT NULL,
    pet_status   TEXT NOT NULL,
    pets_ok      INTEGER NOT NULL,
    smoker       INTEGER NOT NULL,
    smoking_ok   INTEGER NOT NULL,
    drinking     INTEGER NOT NULL,
    cleanliness  INTEGER NOT NULL,
    sleep        TEXT NOT NULL,
    guests       INTEGER NOT NULL,
    noise        INTEGER NOT NULL,
    bio          TEXT NOT NULL DEFAULT '',
    pref_gender  TEXT NOT NULL DEFAULT 'any',
    pref_age_min INTEGER NOT NULL DEFAULT 18,
    pref_age_max INTEGER NOT NULL DEFAULT 99,
    updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS swipes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    from_user  INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    to_user    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    liked      INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (from_user, to_user)
);
CREATE INDEX IF NOT EXISTS idx_swipes_to ON swipes(to_user);

CREATE TABLE IF NOT EXISTS model_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    n_samples  INTEGER NOT NULL,
    n_liked    INTEGER NOT NULL,
    accuracy   REAL,
    auc        REAL,
    intercept  REAL NOT NULL,
    coefs      TEXT NOT NULL,
    features   TEXT NOT NULL
);
"""


def connect(path):
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(path):
    conn = connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()

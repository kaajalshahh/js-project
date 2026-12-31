"""
Secure Authentication Backend API (Python / Flask)

Features:
- Seeded user account: username `kajalshah` / password `123456` (bcrypt hashed)
- Real JWT (HS256) Access Token (15 min) + Rotating Refresh Token (7 days)
- Stored in cookies:
  - access_token  (HttpOnly, SameSite=Lax, path=/)
  - refresh_token (HttpOnly, SameSite=Lax, path=/api/auth)
  - csrf_token    (SameSite=Lax, path=/)
  - vaultauth_user (SameSite=Lax, path=/ — displays active username)
- bcrypt (cost 12) salted password hashing
- SQLite persistent storage with parameterized queries & WAL mode
- CSRF double-submit token + single-use cryptographic Nonce (replay protection)
- Account lockout after 5 failed attempts + per-IP sliding-window rate limiting
- Security audit log table & strict HTTP security headers
- Works seamlessly on http://127.0.0.1:5000, Live Server (:5500), and file://
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import bcrypt
import jwt
from flask import Flask, Response, jsonify, make_response, request, send_from_directory

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("/tmp") if os.environ.get("VERCEL") else BASE_DIR
DB_PATH = DATA_DIR / "users.db"
SECRET_KEY_PATH = DATA_DIR / ".secret_key"
LOGIN_HTML_PATH = BASE_DIR / "login.html"

JWT_ISSUER = "secure-auth-app"
JWT_AUDIENCE = "secure-auth-web"
ACCESS_TOKEN_TTL = timedelta(minutes=15)
REFRESH_TOKEN_TTL = timedelta(days=7)
NONCE_TTL_SECONDS = 300  # 5 minutes
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 300  # 5 minutes
RATE_LIMIT_WINDOW = 60  # seconds
RATE_LIMIT_MAX_REQUESTS = 30

# Set COOKIE_SECURE=true in production behind HTTPS
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "false").lower() == "true"
COOKIE_SAMESITE = "Lax"

ACCESS_COOKIE_NAME = "access_token"
REFRESH_COOKIE_NAME = "refresh_token"
CSRF_COOKIE_NAME = "csrf_token"
USER_COOKIE_NAME = "vaultauth_user"

ALLOWED_CROSS_ORIGINS = {
    "http://127.0.0.1:5000",
    "http://localhost:5000",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:5501",
    "http://localhost:5501",
    "null",  # when opened directly via file://
}

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def load_or_create_secret() -> str:
    env_secret = os.environ.get("JWT_SECRET_KEY")
    if env_secret and len(env_secret) >= 32:
        return env_secret

    if SECRET_KEY_PATH.exists():
        stored = SECRET_KEY_PATH.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored

    generated = secrets.token_urlsafe(48)
    SECRET_KEY_PATH.write_text(generated, encoding="utf-8")
    try:
        os.chmod(SECRET_KEY_PATH, 0o600)
    except OSError:
        pass
    return generated


JWT_SECRET_KEY = load_or_create_secret()
DUMMY_PASSWORD_HASH = bcrypt.hashpw(b"timing-safe-dummy-password", bcrypt.gensalt(rounds=12))

app = Flask(__name__, static_folder=None)
app.config["SECRET_KEY"] = JWT_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB max body

# ---------------------------------------------------------------------------
# In-memory Rate Limiter (thread-safe sliding window)
# ---------------------------------------------------------------------------
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def is_rate_limited(bucket_key: str, max_requests: int = RATE_LIMIT_MAX_REQUESTS, window: int = RATE_LIMIT_WINDOW) -> tuple[bool, int]:
    now = time.monotonic()
    with _rate_lock:
        dq = _rate_buckets[bucket_key]
        while dq and now - dq[0] > window:
            dq.popleft()
        if len(dq) >= max_requests:
            retry_after = max(1, int(window - (now - dq[0])))
            return True, retry_after
        dq.append(now)
        return False, 0


def client_ip() -> str:
    return (request.remote_addr or "unknown").strip()


def is_file_origin() -> bool:
    return request.headers.get("Origin") == "null"


# ---------------------------------------------------------------------------
# Database Layer (SQLite + WAL + Parameterized Queries)
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until REAL,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS refresh_tokens (
                jti TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                expires_at REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS nonces (
                nonce TEXT PRIMARY KEY,
                expires_at REAL NOT NULL,
                used INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT,
                event TEXT NOT NULL,
                ip TEXT,
                user_agent TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_refresh_user_id ON refresh_tokens (user_id);
            CREATE INDEX IF NOT EXISTS idx_nonces_expires ON nonces (expires_at);
            CREATE INDEX IF NOT EXISTS idx_audit_user_id ON audit_logs (user_id);
            """
        )

        # Ensure primary user `kajalshah` / `123456` exists (bcrypt hashed)
        existing = conn.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", ("kajalshah",)).fetchone()
        if not existing and not os.environ.get("VERCEL"):
            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("kajalshah", "kajalshah@example.com", hash_password("123456"), "user", utc_now_iso()),
            )
        elif existing:
            # Keep account unlocked on startup
            conn.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
                (existing["id"],),
            )
        conn.commit()


# ---------------------------------------------------------------------------
# Crypto & Auth Helpers
# ---------------------------------------------------------------------------
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except ValueError:
        return False


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_password_strength(password: str) -> str | None:
    if len(password) < 6:
        return "Password must be at least 6 characters long."
    if len(password) > 128:
        return "Password must be at most 128 characters long."
    return None


def log_audit(conn: sqlite3.Connection, event: str, user_id: int | None = None, username: str | None = None) -> None:
    ua = (request.headers.get("User-Agent") or "")[:200]
    conn.execute(
        """
        INSERT INTO audit_logs (user_id, username, event, ip, user_agent, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, username, event, client_ip(), ua, utc_now_iso()),
    )


def create_nonce(conn: sqlite3.Connection) -> str:
    now_ts = time.time()
    conn.execute("DELETE FROM nonces WHERE expires_at < ? OR used = 1", (now_ts,))
    nonce = secrets.token_urlsafe(24)
    conn.execute(
        "INSERT INTO nonces (nonce, expires_at, used) VALUES (?, ?, 0)",
        (nonce, now_ts + NONCE_TTL_SECONDS),
    )
    return nonce


def consume_nonce(conn: sqlite3.Connection, nonce: str) -> bool:
    if not nonce or len(nonce) < 16:
        return False
    now_ts = time.time()
    row = conn.execute(
        "SELECT nonce, expires_at, used FROM nonces WHERE nonce = ?",
        (nonce,),
    ).fetchone()
    if not row or row["used"] or row["expires_at"] < now_ts:
        return False
    cursor = conn.execute(
        "UPDATE nonces SET used = 1 WHERE nonce = ? AND used = 0",
        (nonce,),
    )
    return cursor.rowcount == 1


def create_access_token(user: sqlite3.Row) -> tuple[str, dict[str, Any]]:
    now = utc_now()
    exp = now + ACCESS_TOKEN_TTL
    jti = secrets.token_hex(16)
    payload: dict[str, Any] = {
        "sub": str(user["id"]),
        "username": user["username"],
        "role": user["role"],
        "type": "access",
        "jti": jti,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm="HS256")
    return token, payload


def create_refresh_token(conn: sqlite3.Connection, user: sqlite3.Row) -> tuple[str, dict[str, Any]]:
    now = utc_now()
    exp = now + REFRESH_TOKEN_TTL
    jti = secrets.token_hex(24)
    payload: dict[str, Any] = {
        "sub": str(user["id"]),
        "type": "refresh",
        "jti": jti,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm="HS256")
    conn.execute(
        """
        INSERT INTO refresh_tokens (jti, user_id, token_hash, revoked, expires_at, created_at)
        VALUES (?, ?, ?, 0, ?, ?)
        """,
        (jti, user["id"], sha256_hex(token), exp.timestamp(), now.isoformat()),
    )
    return token, payload


def decode_token(token: str, expected_type: str) -> dict[str, Any]:
    payload = jwt.decode(
        token,
        JWT_SECRET_KEY,
        algorithms=["HS256"],
        issuer=JWT_ISSUER,
        audience=JWT_AUDIENCE,
        options={"require": ["sub", "exp", "iat", "jti", "type", "iss", "aud"]},
    )
    if payload.get("type") != expected_type:
        raise jwt.InvalidTokenError("Unexpected token type.")
    return payload


def set_auth_cookies(resp: Response, username: str, access_token: str, refresh_token: str, csrf_token: str) -> None:
    resp.set_cookie(
        ACCESS_COOKIE_NAME,
        access_token,
        max_age=int(ACCESS_TOKEN_TTL.total_seconds()),
        httponly=True,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )
    resp.set_cookie(
        REFRESH_COOKIE_NAME,
        refresh_token,
        max_age=int(REFRESH_TOKEN_TTL.total_seconds()),
        httponly=True,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/api/auth",
    )
    resp.set_cookie(
        CSRF_COOKIE_NAME,
        csrf_token,
        max_age=int(REFRESH_TOKEN_TTL.total_seconds()),
        httponly=False,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )
    resp.set_cookie(
        USER_COOKIE_NAME,
        username,
        max_age=int(REFRESH_TOKEN_TTL.total_seconds()),
        httponly=False,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )


def clear_auth_cookies(resp: Response) -> None:
    resp.delete_cookie(ACCESS_COOKIE_NAME, path="/", samesite=COOKIE_SAMESITE)
    resp.delete_cookie(REFRESH_COOKIE_NAME, path="/api/auth", samesite=COOKIE_SAMESITE)
    resp.delete_cookie(USER_COOKIE_NAME, path="/", samesite=COOKIE_SAMESITE)


def verify_csrf() -> bool:
    header_token = request.headers.get("X-CSRF-Token", "")
    # For file:// origin where third-party cookie jar is isolated, rely on the single-use nonce + header token
    if is_file_origin() and header_token:
        return True
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME, "")
    if not cookie_token or not header_token:
        return False
    return hmac.compare_digest(cookie_token, header_token)


def extract_access_token() -> str | None:
    cookie_token = request.cookies.get(ACCESS_COOKIE_NAME)
    if cookie_token:
        return cookie_token
    # Fallback Bearer token only when cookies are unavailable (e.g. file:// origin)
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip() or None
    return None


def serialize_user(user: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "createdAt": user["created_at"],
        "lastLoginAt": user["last_login_at"],
    }


def session_info(payload: dict[str, Any], via_cookie: bool) -> dict[str, Any]:
    return {
        "algorithm": "HS256",
        "storage": "HttpOnly + SameSite=Lax Cookie" if via_cookie else "Bearer Token (file:// fallback)",
        "issuer": payload["iss"],
        "audience": payload["aud"],
        "tokenId": payload["jti"][:10] + "...",
        "issuedAt": datetime.fromtimestamp(payload["iat"], tz=timezone.utc).isoformat(),
        "expiresAt": datetime.fromtimestamp(payload["exp"], tz=timezone.utc).isoformat(),
        "expiresInSeconds": max(0, int(payload["exp"] - time.time())),
        "cookies": [
            {"name": ACCESS_COOKIE_NAME, "flags": "HttpOnly · SameSite=Lax · 15m", "hiddenFromJs": True},
            {"name": REFRESH_COOKIE_NAME, "flags": "HttpOnly · SameSite=Lax · 7d", "hiddenFromJs": True},
            {"name": CSRF_COOKIE_NAME, "flags": "SameSite=Lax · Double-submit", "hiddenFromJs": False},
            {"name": USER_COOKIE_NAME, "flags": "SameSite=Lax · Username", "hiddenFromJs": False},
        ],
    }


def attach_file_fallback_tokens(body: dict[str, Any], access_token: str, refresh_token: str) -> None:
    if is_file_origin():
        body["accessToken"] = access_token
        body["refreshToken"] = refresh_token


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------
def require_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        cookie_present = bool(request.cookies.get(ACCESS_COOKIE_NAME))
        token = extract_access_token()
        if not token:
            return jsonify({"error": "Authentication required."}), 401
        try:
            payload = decode_token(token, "access")
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Access token expired.", "code": "TOKEN_EXPIRED"}), 401
        except jwt.InvalidTokenError:
            return jsonify({"error": "Invalid authentication token."}), 401

        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE id = ?", (int(payload["sub"]),)).fetchone()
        if not user:
            return jsonify({"error": "User not found."}), 401

        request.current_user = user  # type: ignore[attr-defined]
        request.jwt_payload = payload  # type: ignore[attr-defined]
        request.auth_via_cookie = cookie_present  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------------------
# CORS Preflight & Security Headers Middleware
# ---------------------------------------------------------------------------
@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        origin = request.headers.get("Origin")
        if origin in ALLOWED_CROSS_ORIGINS:
            resp = make_response("", 204)
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Credentials"] = "true"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-CSRF-Token, X-Request-Nonce, Authorization"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Vary"] = "Origin"
            return resp


@app.after_request
def apply_security_headers(response: Response) -> Response:
    origin = request.headers.get("Origin")
    if origin in ALLOWED_CROSS_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Vary"] = "Origin"

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "0"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data:; "
        "connect-src 'self' http://127.0.0.1:5000 http://localhost:5000; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self';"
    )
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        response.headers["Pragma"] = "no-cache"
    return response


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "python-jwt-auth-api", "timestamp": utc_now_iso()})


@app.get("/api/auth/csrf")
def get_csrf_and_nonce():
    csrf_token = request.cookies.get(CSRF_COOKIE_NAME) or secrets.token_urlsafe(32)
    with get_db() as conn:
        nonce = create_nonce(conn)
        conn.commit()

    resp = make_response(
        jsonify(
            {
                "csrfToken": csrf_token,
                "nonce": nonce,
                "nonceExpiresInSeconds": NONCE_TTL_SECONDS,
            }
        )
    )
    resp.set_cookie(
        CSRF_COOKIE_NAME,
        csrf_token,
        max_age=int(REFRESH_TOKEN_TTL.total_seconds()),
        httponly=False,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )
    resp.headers["X-CSRF-Token"] = csrf_token
    return resp


@app.post("/api/auth/register")
def register():
    limited, retry_after = is_rate_limited(f"register:{client_ip()}", max_requests=15, window=60)
    if limited:
        return jsonify({"error": f"Too many requests. Try again in {retry_after}s."}), 429

    if not verify_csrf():
        return jsonify({"error": "Invalid or missing CSRF token. Refresh and try again."}), 403

    data = request.get_json(silent=True) or {}
    username = str(data.get("username") or "").strip()
    email = str(data.get("email") or "").strip().lower()
    password = str(data.get("password") or "")
    nonce = request.headers.get("X-Request-Nonce", "")

    if not USERNAME_RE.match(username):
        return jsonify({"error": "Username must be 3-32 characters (letters, numbers, _, ., -)."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Please provide a valid email address."}), 400
    pwd_error = validate_password_strength(password)
    if pwd_error:
        return jsonify({"error": pwd_error}), 400

    with get_db() as conn:
        if not consume_nonce(conn, nonce):
            next_nonce = create_nonce(conn)
            conn.commit()
            return jsonify({"error": "Invalid or expired request nonce. Please retry.", "nonce": next_nonce}), 403

        existing = conn.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (username, email),
        ).fetchone()
        if existing:
            next_nonce = create_nonce(conn)
            conn.commit()
            return jsonify({"error": "An account with that username or email already exists.", "nonce": next_nonce}), 409

        password_hash = hash_password(password)
        now_iso = utc_now_iso()
        cursor = conn.execute(
            """
            INSERT INTO users (username, email, password_hash, role, created_at, last_login_at)
            VALUES (?, ?, ?, 'user', ?, ?)
            """,
            (username, email, password_hash, now_iso, now_iso),
        )
        user_id = cursor.lastrowid
        user = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        access_token, access_payload = create_access_token(user)
        refresh_token, _ = create_refresh_token(conn, user)
        log_audit(conn, "REGISTER_SUCCESS", user["id"], user["username"])
        next_nonce = create_nonce(conn)
        conn.commit()

    csrf_token = secrets.token_urlsafe(32)
    body: dict[str, Any] = {
        "message": "Account created securely.",
        "user": serialize_user(user),
        "session": session_info(access_payload, not is_file_origin()),
        "csrfToken": csrf_token,
        "nonce": next_nonce,
    }
    attach_file_fallback_tokens(body, access_token, refresh_token)
    resp = make_response(jsonify(body), 201)
    set_auth_cookies(resp, user["username"], access_token, refresh_token, csrf_token)
    return resp


@app.post("/api/auth/login")
def login():
    limited, retry_after = is_rate_limited(f"login:{client_ip()}", max_requests=25, window=60)
    if limited:
        return jsonify({"error": f"Too many login attempts. Try again in {retry_after}s."}), 429

    if not verify_csrf():
        return jsonify({"error": "Invalid or missing CSRF token. Refresh and try again."}), 403

    data = request.get_json(silent=True) or {}
    identifier = str(data.get("username") or data.get("email") or "").strip()
    password = str(data.get("password") or "")
    nonce = request.headers.get("X-Request-Nonce", "")

    if not identifier or not password:
        return jsonify({"error": "Username/email and password are required."}), 400

    with get_db() as conn:
        if not consume_nonce(conn, nonce):
            next_nonce = create_nonce(conn)
            conn.commit()
            return jsonify({"error": "Invalid or expired request nonce. Please retry.", "nonce": next_nonce}), 403

        user = conn.execute(
            "SELECT * FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (identifier, identifier),
        ).fetchone()

        if not user:
            bcrypt.checkpw(password.encode("utf-8"), DUMMY_PASSWORD_HASH)
            log_audit(conn, "LOGIN_FAILED_UNKNOWN_USER", None, identifier[:64])
            next_nonce = create_nonce(conn)
            conn.commit()
            return jsonify({"error": "Invalid username or password.", "nonce": next_nonce}), 401

        now_ts = time.time()
        if user["locked_until"] and user["locked_until"] > now_ts:
            remaining = int(user["locked_until"] - now_ts)
            log_audit(conn, "LOGIN_BLOCKED_LOCKED", user["id"], user["username"])
            next_nonce = create_nonce(conn)
            conn.commit()
            return (
                jsonify(
                    {
                        "error": f"Account temporarily locked due to failed attempts. Try again in {remaining}s.",
                        "nonce": next_nonce,
                    }
                ),
                423,
            )

        if not verify_password(password, user["password_hash"]):
            failed = int(user["failed_attempts"]) + 1
            locked_until = now_ts + LOCKOUT_SECONDS if failed >= MAX_FAILED_ATTEMPTS else None
            conn.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                (failed, locked_until, user["id"]),
            )
            log_audit(conn, "LOGIN_FAILED_BAD_PASSWORD", user["id"], user["username"])
            next_nonce = create_nonce(conn)
            conn.commit()
            if locked_until:
                return (
                    jsonify(
                        {
                            "error": f"Too many failed attempts. Account locked for {LOCKOUT_SECONDS // 60} minutes.",
                            "nonce": next_nonce,
                        }
                    ),
                    423,
                )
            remaining_tries = MAX_FAILED_ATTEMPTS - failed
            return (
                jsonify(
                    {
                        "error": f"Invalid username or password. {remaining_tries} attempt(s) remaining.",
                        "nonce": next_nonce,
                    }
                ),
                401,
            )

        now_iso = utc_now_iso()
        conn.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = NULL, last_login_at = ? WHERE id = ?",
            (now_iso, user["id"]),
        )
        user = conn.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
        access_token, access_payload = create_access_token(user)
        refresh_token, _ = create_refresh_token(conn, user)
        log_audit(conn, "LOGIN_SUCCESS", user["id"], user["username"])
        next_nonce = create_nonce(conn)
        conn.commit()

    csrf_token = secrets.token_urlsafe(32)
    body: dict[str, Any] = {
        "message": "Signed in securely with JWT cookies.",
        "user": serialize_user(user),
        "session": session_info(access_payload, not is_file_origin()),
        "csrfToken": csrf_token,
        "nonce": next_nonce,
    }
    attach_file_fallback_tokens(body, access_token, refresh_token)
    resp = make_response(jsonify(body))
    set_auth_cookies(resp, user["username"], access_token, refresh_token, csrf_token)
    return resp


@app.post("/api/auth/refresh")
def refresh_session():
    if not verify_csrf():
        return jsonify({"error": "Invalid or missing CSRF token."}), 403

    data = request.get_json(silent=True) or {}
    token = request.cookies.get(REFRESH_COOKIE_NAME) or (data.get("refreshToken") if is_file_origin() else None)
    if not token:
        return jsonify({"error": "No refresh token available."}), 401

    try:
        payload = decode_token(token, "refresh")
    except jwt.InvalidTokenError:
        resp = make_response(jsonify({"error": "Refresh token expired or invalid."}), 401)
        clear_auth_cookies(resp)
        return resp

    with get_db() as conn:
        record = conn.execute(
            "SELECT * FROM refresh_tokens WHERE jti = ?",
            (payload["jti"],),
        ).fetchone()
        if not record or record["revoked"] or not hmac.compare_digest(record["token_hash"], sha256_hex(token)):
            conn.execute("UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ?", (int(payload["sub"]),))
            log_audit(conn, "REFRESH_REUSE_DETECTED", int(payload["sub"]), None)
            conn.commit()
            resp = make_response(jsonify({"error": "Session invalidated for security. Please sign in again."}), 401)
            clear_auth_cookies(resp)
            return resp

        user = conn.execute("SELECT * FROM users WHERE id = ?", (int(payload["sub"]),)).fetchone()
        if not user:
            return jsonify({"error": "User not found."}), 401

        conn.execute("UPDATE refresh_tokens SET revoked = 1 WHERE jti = ?", (payload["jti"],))
        access_token, access_payload = create_access_token(user)
        new_refresh_token, _ = create_refresh_token(conn, user)
        log_audit(conn, "TOKEN_REFRESHED", user["id"], user["username"])
        conn.commit()

    csrf_token = secrets.token_urlsafe(32)
    body: dict[str, Any] = {
        "message": "Session rotated securely.",
        "user": serialize_user(user),
        "session": session_info(access_payload, not is_file_origin()),
        "csrfToken": csrf_token,
    }
    attach_file_fallback_tokens(body, access_token, new_refresh_token)
    resp = make_response(jsonify(body))
    set_auth_cookies(resp, user["username"], access_token, new_refresh_token, csrf_token)
    return resp


@app.post("/api/auth/logout")
def logout():
    if not verify_csrf():
        return jsonify({"error": "Invalid or missing CSRF token."}), 403

    data = request.get_json(silent=True) or {}
    refresh_token = request.cookies.get(REFRESH_COOKIE_NAME) or (data.get("refreshToken") if is_file_origin() else None)
    user_id = None
    username = None

    with get_db() as conn:
        if refresh_token:
            try:
                payload = decode_token(refresh_token, "refresh")
                user_id = int(payload["sub"])
                conn.execute("UPDATE refresh_tokens SET revoked = 1 WHERE jti = ?", (payload["jti"],))
                user = conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
                username = user["username"] if user else None
            except jwt.InvalidTokenError:
                pass
        log_audit(conn, "LOGOUT", user_id, username)
        next_nonce = create_nonce(conn)
        conn.commit()

    csrf_token = secrets.token_urlsafe(32)
    resp = make_response(
        jsonify(
            {
                "message": "Signed out and cookies cleared.",
                "csrfToken": csrf_token,
                "nonce": next_nonce,
            }
        )
    )
    clear_auth_cookies(resp)
    resp.set_cookie(
        CSRF_COOKIE_NAME,
        csrf_token,
        max_age=int(REFRESH_TOKEN_TTL.total_seconds()),
        httponly=False,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )
    return resp


@app.get("/api/auth/me")
@require_auth
def get_me():
    user = request.current_user  # type: ignore[attr-defined]
    payload = request.jwt_payload  # type: ignore[attr-defined]
    via_cookie = bool(getattr(request, "auth_via_cookie", True))
    with get_db() as conn:
        logs = conn.execute(
            """
            SELECT event, ip, created_at
            FROM audit_logs
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 8
            """,
            (user["id"],),
        ).fetchall()

    return jsonify(
        {
            "user": serialize_user(user),
            "session": session_info(payload, via_cookie),
            "auditLogs": [
                {"event": row["event"], "ip": row["ip"], "createdAt": row["created_at"]}
                for row in logs
            ],
            "securityControls": [
                {"name": "JWT Access Token", "detail": "HS256 signed, 15m TTL, issuer/audience verified"},
                {"name": "Refresh Token Rotation", "detail": "7d rotating token, SHA-256 hashed in SQLite"},
                {"name": "HttpOnly Cookie Storage", "detail": "access_token & refresh_token hidden from JS"},
                {"name": "CSRF & Nonce Protection", "detail": "Double-submit CSRF + single-use replay nonce"},
                {"name": "Password Hashing", "detail": "bcrypt salted hash (cost factor 12)"},
                {"name": "Rate Limit & Lockout", "detail": "IP throttling + 5-attempt account lockout"},
            ],
        }
    )


# ---------------------------------------------------------------------------
# Serve login.html
# ---------------------------------------------------------------------------
@app.get("/")
@app.get("/login")
@app.get("/login.html")
def serve_login_page():
    if LOGIN_HTML_PATH.is_file():
        return send_from_directory(BASE_DIR, "login.html")
    return jsonify({"error": "login.html not found."}), 404


# Initialize database immediately so both direct run & WSGI import work
init_db()

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting Secure Auth Server on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)

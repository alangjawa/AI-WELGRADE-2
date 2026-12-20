"""AI-WELGRADE lecturer verification: storage, email and rules (no Streamlit here, so it can be tested and
used by daily_digest.py).

Storage: LocalStore (SQLite + image folder, laptop only) or SupabaseStore (online). Both offer the same few
operations, so every rule below runs the same code in both places.
"""
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime, make_msgid
from pathlib import Path

MYT = timezone(timedelta(hours=8), "MYT")
CLASSES = ["good_weld", "moderate_weld", "bad_weld"]
CLASS_NAMES = {"good_weld": "Good Weld", "moderate_weld": "Moderate Weld", "bad_weld": "Bad Weld"}
STATUS = {"pending": "Menunggu", "verified": "Disahkan", "rejected": "Ditolak"}

TOKEN_HOURS = 24
MAX_PIN_FAILS, LOCK_MINUTES = 5, 15
MAX_LINKS_PER_HOUR = 3
MAX_PER_STUDENT_DAY = 5      # submissions per student email in 24 hours
MAX_TOTAL_DAY = 150          # all submissions in 24 hours (each one sends email; Gmail allows ~500 a day)

SCHEMA = {
    "lecturers": ["id", "name", "email", "pin_hash", "active", "failed_attempts", "locked_until", "created_at"],
    "submissions": ["id", "student_name", "student_email", "class", "welding_process", "project_type", "image_url",
                    "ai_class", "ai_confidence", "ai_scores", "lecturer_class", "final_scores", "lecturer_comment",
                    "reject_reason", "lecturer_id", "status", "is_duplicate", "bulk_verified", "consent_pdpa",
                    "consent_dataset", "app_version", "created_at", "verified_at"],
    "login_tokens": ["id", "lecturer_id", "token_hash", "expires_at", "used", "created_at"],
    "audit_log": ["id", "submission_id", "actor", "action", "detail", "created_at"],
}
JSON_COLS = {"ai_scores", "final_scores", "detail"}
BOOL_COLS = {"active", "is_duplicate", "bulk_verified", "consent_pdpa", "consent_dataset", "used"}


class VerifyError(Exception):
    """A message that is safe to show to the user."""


def utcnow():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def parse(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def local_text(s):
    return parse(s).astimezone(MYT).strftime("%d/%m/%Y %H:%M") if s else "-"


# ---------------------------------------------------------------- storage
class LocalStore:
    kind = "local"

    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        with self._db() as c:
            for t, cols in SCHEMA.items():
                c.execute(f'CREATE TABLE IF NOT EXISTS {t} (' + ", ".join(
                    f'"{x}"' + (" PRIMARY KEY" if x == "id" else "") for x in cols) + ")")

    def _db(self):
        return _Conn(self.dir / "verify.db")

    @staticmethod
    def _out(v, col):
        if col in JSON_COLS and v is not None:
            return json.dumps(v, ensure_ascii=False)
        return int(v) if col in BOOL_COLS and v is not None else v

    @staticmethod
    def _row(r):
        return {k: (json.loads(v) if k in JSON_COLS and v is not None else bool(v) if k in BOOL_COLS and v is not None else v)
                for k, v in dict(r).items()}

    def _where(self, table, eq, gte):
        parts, vals = [], []
        for op, cond in (("=", eq or {}), (">=", gte or {})):
            for k, v in cond.items():
                assert k in SCHEMA[table]
                if v is None:
                    parts.append(f'"{k}" IS NULL')
                else:
                    parts.append(f'"{k}" {op} ?'); vals.append(self._out(v, k))
        return (" WHERE " + " AND ".join(parts) if parts else ""), vals

    def insert(self, table, row):
        assert set(row) <= set(SCHEMA[table])
        with self._db() as c:
            c.execute(f'INSERT INTO {table} ({", ".join(chr(34) + k + chr(34) for k in row)}) VALUES ({", ".join("?" * len(row))})',
                      [self._out(v, k) for k, v in row.items()])
        return row

    def select(self, table, eq=None, gte=None):
        w, v = self._where(table, eq, gte)
        with self._db() as c:
            return [self._row(r) for r in c.execute(f"SELECT * FROM {table}{w} ORDER BY created_at DESC", v)]

    def update(self, table, eq, patch):
        """Change the rows that match ALL of eq; returns the changed rows (empty = nothing matched)."""
        assert eq and set(patch) <= set(SCHEMA[table])
        w, v = self._where(table, eq, None)
        with self._db() as c:
            return [self._row(r) for r in c.execute(
                f'UPDATE {table} SET {", ".join(chr(34) + k + chr(34) + " = ?" for k in patch)}{w} RETURNING *',
                [self._out(x, k) for k, x in patch.items()] + v).fetchall()]

    def delete(self, table, eq):
        assert eq
        w, v = self._where(table, eq, None)
        with self._db() as c:
            c.execute(f"DELETE FROM {table}{w}", v)

    def put_image(self, name, data):
        (self.dir / "images" / name).write_bytes(data)

    def get_image(self, name):
        return (self.dir / "images" / name).read_bytes()

    def delete_image(self, name):
        (self.dir / "images" / name).unlink(missing_ok=True)


class _Conn:
    """SQLite connection that commits, rolls back on error and always closes."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.c = sqlite3.connect(self.path, timeout=15)
        self.c.row_factory = sqlite3.Row
        return self.c

    def __exit__(self, et, ev, tb):
        self.c.rollback() if et else self.c.commit()
        self.c.close()


class SupabaseStore:
    """Supabase over its REST API with the server-side key (never sent to the browser)."""
    kind = "supabase"
    PAGE = 1000

    def __init__(self, url, key, bucket="welds"):
        import requests
        self.url, self.bucket = url.rstrip("/"), bucket
        self.s = requests.Session()
        self.s.headers["apikey"] = key
        if key.startswith("eyJ"):       # old-style service_role key is a JWT and is also needed here
            self.s.headers["Authorization"] = f"Bearer {key}"

    def _call(self, method, path, **kw):
        r = self.s.request(method, self.url + path, timeout=20, **kw)
        if r.status_code >= 400:
            # the response body can repeat personal data, so only the code is kept
            raise RuntimeError(f"Supabase {method} {path.split('?')[0]} failed ({r.status_code})")
        return r

    @staticmethod
    def _params(eq=None, gte=None):
        f = lambda v: str(v).lower() if isinstance(v, bool) else str(v)
        return [(k, "is.null" if v is None else f"eq.{f(v)}") for k, v in (eq or {}).items()] + \
               [(k, f"gte.{f(v)}") for k, v in (gte or {}).items()]

    def insert(self, table, row):
        self._call("POST", f"/rest/v1/{table}", json=row, headers={"Prefer": "return=minimal"})
        return row

    def select(self, table, eq=None, gte=None):
        out = []
        while True:
            page = self._call("GET", f"/rest/v1/{table}", params=self._params(eq, gte) + [
                ("select", "*"), ("order", "created_at.desc,id"), ("limit", self.PAGE), ("offset", len(out))]).json()
            out += page
            if len(page) < self.PAGE:
                return out

    def update(self, table, eq, patch):
        assert eq
        return self._call("PATCH", f"/rest/v1/{table}", params=self._params(eq), json=patch,
                          headers={"Prefer": "return=representation"}).json()

    def delete(self, table, eq):
        assert eq
        self._call("DELETE", f"/rest/v1/{table}", params=self._params(eq))

    def put_image(self, name, data):
        self._call("POST", f"/storage/v1/object/{self.bucket}/{name}", data=data, headers={"Content-Type": "image/jpeg"})

    def get_image(self, name):
        return self._call("GET", f"/storage/v1/object/authenticated/{self.bucket}/{name}").content

    def delete_image(self, name):
        self._call("DELETE", f"/storage/v1/object/{self.bucket}", json={"prefixes": [name]})


# ---------------------------------------------------------------- email
class Mailer:
    """Sends through Gmail SMTP, or (laptop) saves each email as a file in an outbox folder."""
    def __init__(self, user=None, password=None, outbox=None, host="smtp.gmail.com", port=587):
        self.user, self.password, self.host, self.port = user, password, host, port
        self.outbox = Path(outbox) if outbox else None
        if self.outbox:
            self.outbox.mkdir(parents=True, exist_ok=True)

    def send(self, to, subject, text, attachment=None):
        m = EmailMessage()
        m["From"] = f"AI-WELGRADE <{self.user or 'outbox@localhost'}>"
        m["To"] = to
        m["Subject"] = " ".join(subject.split())
        m["Date"] = format_datetime(utcnow())
        m["Message-ID"] = make_msgid(domain=(self.user or "outbox@localhost").split("@")[-1])
        if self.user:
            m["Reply-To"] = self.user
        m.set_content(text)
        if attachment:
            m.add_attachment(attachment[1], maintype="application", subtype="pdf", filename=attachment[0])
        if self.outbox:
            (self.outbox / f"{utcnow():%Y%m%d_%H%M%S}_{secrets.token_hex(3)}.eml").write_bytes(m.as_bytes())
            return
        with smtplib.SMTP(self.host, self.port, timeout=20) as s:
            s.starttls(context=ssl.create_default_context())
            s.login(self.user, self.password)
            s.send_message(m)


# ---------------------------------------------------------------- secrets
def hash_secret(value, salt=None):
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(value.encode(), salt=salt, n=2 ** 14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_secret(value, stored):
    try:
        _, salt, h = stored.split("$")
        return hmac.compare_digest(hash_secret(value, bytes.fromhex(salt)).split("$")[2], h)
    except (ValueError, AttributeError):
        return False


_DUMMY = hash_secret(secrets.token_hex(8))
token_hash = lambda t: hashlib.sha256(t.encode()).hexdigest()
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)+$")


def clean_email(e):
    e = (e or "").strip().lower()
    if len(e) > 200 or not EMAIL_RE.match(e):
        raise VerifyError("Alamat email tidak sah.")
    return e


def clean_text(s, limit):
    return " ".join("".join(ch for ch in (s or "") if ch.isprintable() or ch in "\n\t ").split())[:limit]


def semester_start(now=None):
    """Semesters: January-June and July-December."""
    n = (now or utcnow()).astimezone(MYT)
    return n.replace(month=1 if n.month < 7 else 7, day=1, hour=0, minute=0, second=0, microsecond=0)


def total(scores):
    return sum(scores.values()), 5 * len(scores)


def csv_safe(v):
    """A cell starting with = + - @ would run as a formula when the CSV is opened in Excel."""
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v


# ---------------------------------------------------------------- rules
class Verify:
    def __init__(self, store, mailer, app_url, admin_hash=None):
        self.store, self.mailer, self.app_url, self.admin_hash = store, mailer, app_url.rstrip("/"), admin_hash

    def log(self, actor, action, submission_id=None, **detail):
        self.store.insert("audit_log", {"id": str(uuid.uuid4()), "submission_id": submission_id, "actor": actor,
                                        "action": action, "detail": detail, "created_at": iso(utcnow())})

    def _mail(self, sub_id, kind, *a):
        """An email problem never undoes the saved record; it is logged and reported as False."""
        try:
            self.mailer.send(*a)
            return True
        except Exception as e:
            self.log("system", "email_failed", sub_id, kind=kind, error=type(e).__name__)
            return False

    # ---- lecturers
    def lecturers(self, active_only=True):
        return sorted(self.store.select("lecturers", {"active": True} if active_only else None), key=lambda r: r["name"].lower())

    def lecturer(self, lid):
        r = self.store.select("lecturers", {"id": lid})
        return r[0] if r and r[0]["active"] else None

    @staticmethod
    def check_pin(pin):
        if not re.fullmatch(r"\d{6,12}", pin or "") or len(set(pin)) < 3 or pin in "01234567890123456789" or pin in "98765432109876543210":
            raise VerifyError("PIN mesti 6 hingga 12 digit dan tidak terlalu mudah (bukan 111111 atau 123456).")

    def add_lecturer(self, name, email, pin):
        name, email = clean_text(name, 120), clean_email(email)
        if not name:
            raise VerifyError("Nama pensyarah diperlukan.")
        self.check_pin(pin)
        if self.store.select("lecturers", {"email": email}):
            raise VerifyError("Email pensyarah ini sudah didaftarkan.")
        if any(r["name"].lower() == name.lower() for r in self.lecturers(active_only=False)):     # students choose by name
            raise VerifyError("Nama ini sudah didaftarkan. Tambah jabatan atau nama penuh supaya pelajar dapat membezakannya.")
        row = self.store.insert("lecturers", {
            "id": str(uuid.uuid4()), "name": name, "email": email, "pin_hash": hash_secret(pin), "active": True,
            "failed_attempts": 0, "locked_until": None, "created_at": iso(utcnow())})
        self.log("admin", "lecturer_added", lecturer_id=row["id"])
        return row

    def set_lecturer(self, lid, active=None, pin=None):
        patch = {}
        if active is not None:
            patch["active"] = active
        if pin:
            self.check_pin(pin)
            patch.update(pin_hash=hash_secret(pin), failed_attempts=0, locked_until=None)
        if patch:
            self.store.update("lecturers", {"id": lid}, patch)
            self.log("admin", "lecturer_changed", lecturer_id=lid, changed=[k for k in patch if k != "locked_until"])

    def login_pin(self, email, pin):
        bad = VerifyError("Email atau PIN tidak betul. Semak email yang didaftarkan oleh admin dan PIN AI-WELGRADE anda (bukan kata laluan email), "
                          f"kemudian cuba lagi. Selepas 5 cubaan salah, akaun dikunci {LOCK_MINUTES} minit; anda masih boleh minta pautan log masuk.")
        r = self.store.select("lecturers", {"email": (email or "").strip().lower(), "active": True})
        if not r:
            check_secret(pin or "", _DUMMY)      # same work, so unknown emails do not answer faster
            raise bad
        r = r[0]
        if r["locked_until"] and parse(r["locked_until"]) > utcnow():
            raise bad
        if not check_secret(pin or "", r["pin_hash"]):
            fails = (0 if r["locked_until"] else r["failed_attempts"] or 0) + 1
            self.store.update("lecturers", {"id": r["id"]}, {
                "failed_attempts": fails,
                "locked_until": iso(utcnow() + timedelta(minutes=LOCK_MINUTES)) if fails >= MAX_PIN_FAILS else None})
            self.log("system", "login_failed", lecturer_id=r["id"])
            raise bad
        self.store.update("lecturers", {"id": r["id"]}, {"failed_attempts": 0, "locked_until": None})
        self.log(r["id"], "login_pin")
        return r["id"]

    def new_link(self, lid):
        t = secrets.token_urlsafe(32)
        self.store.insert("login_tokens", {"id": str(uuid.uuid4()), "lecturer_id": lid, "token_hash": token_hash(t),
                                           "expires_at": iso(utcnow() + timedelta(hours=TOKEN_HOURS)), "used": False,
                                           "created_at": iso(utcnow())})
        return f"{self.app_url}/?verify={t}"

    def request_link(self, email):
        """Always silent about whether the email is registered."""
        r = self.store.select("lecturers", {"email": (email or "").strip().lower(), "active": True})
        if not r:
            return
        recent = self.store.select("login_tokens", {"lecturer_id": r[0]["id"]}, {"created_at": iso(utcnow() - timedelta(hours=1))})
        if len(recent) >= MAX_LINKS_PER_HOUR:
            return
        self._mail(None, "login_link", r[0]["email"], "AI-WELGRADE: pautan log masuk pensyarah",
                   f"Salam {r[0]['name']},\n\nPautan log masuk anda (sekali guna, luput dalam {TOKEN_HOURS} jam):\n"
                   f"{self.new_link(r[0]['id'])}\n\nAbaikan email ini jika anda tidak memintanya.\n")

    def login_token(self, token):
        bad = VerifyError("Pautan ini tidak sah, sudah digunakan atau sudah luput. Log masuk dengan PIN atau minta pautan baru.")
        r = self.store.select("login_tokens", {"token_hash": token_hash(token or "")})
        if not r or r[0]["used"] or parse(r[0]["expires_at"]) < utcnow() or not self.lecturer(r[0]["lecturer_id"]):
            raise bad
        # one atomic step: of two clicks at the same moment, only one gets in
        if not self.store.update("login_tokens", {"id": r[0]["id"], "used": False}, {"used": True}):
            raise bad
        self.log(r[0]["lecturer_id"], "login_link")
        return r[0]["lecturer_id"]

    def login_admin(self, password):
        since = iso(utcnow() - timedelta(minutes=LOCK_MINUTES))
        if len(self.store.select("audit_log", {"action": "admin_login_failed"}, {"created_at": since})) >= MAX_PIN_FAILS:
            raise VerifyError(f"Terlalu banyak cubaan. Cuba lagi selepas {LOCK_MINUTES} minit.")
        if not self.admin_hash or not check_secret(password or "", self.admin_hash):
            self.log("system", "admin_login_failed")
            raise VerifyError("Kata laluan admin tidak betul.")
        self.log("admin", "admin_login")

    # ---- students
    def submit(self, *, name, klass, email, email2, lecturer_id, consent, consent_dataset, image_jpeg, process, project,
               ai_class, confidence, scores, app_version):
        name, klass = clean_text(name, 120), clean_text(klass, 60)
        if not name or not klass:
            raise VerifyError("Isi nama dan kelas anda.")
        email = clean_email(email)
        if email != (email2 or "").strip().lower():
            raise VerifyError("Kedua-dua email tidak sama. Semak ejaan email anda.")
        if not consent:
            raise VerifyError("Tandakan kotak persetujuan PDPA untuk menghantar.")
        lect = self.lecturer(lecturer_id)
        if not lect:
            raise VerifyError("Pilih pensyarah daripada senarai.")
        if ai_class not in CLASSES or not scores:
            raise VerifyError("Keputusan AI tidak lengkap. Jalankan analisis semula.")
        day = self.store.select("submissions", None, {"created_at": iso(utcnow() - timedelta(hours=24))})
        if sum(r["student_email"] == email for r in day) >= MAX_PER_STUDENT_DAY or len(day) >= MAX_TOTAL_DAY:
            raise VerifyError("Had penghantaran harian telah dicapai. Cuba lagi esok.")
        same = lambda a, b: " ".join(a.lower().split()) == " ".join(b.lower().split())
        dup = any(same(r["student_name"], name) and same(r["class"], klass) and r["status"] != "rejected"
                  for r in self.store.select("submissions", {"project_type": project}, {"created_at": iso(semester_start())}))
        sid = str(uuid.uuid4())
        self.store.put_image(f"{sid}.jpg", image_jpeg)
        row = {"id": sid, "student_name": name, "student_email": email, "class": klass, "welding_process": process,
               "project_type": project, "image_url": f"{sid}.jpg", "ai_class": ai_class, "ai_confidence": round(float(confidence), 2),
               "ai_scores": {k: int(v) for k, v in scores.items()}, "lecturer_class": None, "final_scores": None,
               "lecturer_comment": None, "reject_reason": None, "lecturer_id": lect["id"], "status": "pending",
               "is_duplicate": dup, "bulk_verified": False, "consent_pdpa": True, "consent_dataset": bool(consent_dataset),
               "app_version": app_version, "created_at": iso(utcnow()), "verified_at": None}
        try:
            self.store.insert("submissions", row)
        except Exception:
            self.store.delete_image(f"{sid}.jpg")     # no photo may be left without a record
            raise
        self.log("student", "submitted", sid, duplicate=dup)
        mailed = self._mail(sid, "received", email, "AI-WELGRADE: penghantaran anda telah diterima",
                            f"Salam {name},\n\nPenghantaran anda telah diterima dan sedang menunggu pengesahan {lect['name']}.\n\n"
                            f"No. rujukan: {sid[:8].upper()}\nKelas: {klass}\nProjek: {project}\n"
                            f"Skor awal AI: {total(scores)[0]} / {total(scores)[1]} ({CLASS_NAMES[ai_class]})\n\n"
                            "Skor AI ialah penilaian awal. Markah muktamad ditentukan oleh pensyarah dan akan dihantar ke email ini.\n\n"
                            "Jika email ini masuk ke folder Spam, tandakan Not spam supaya keputusan anda sampai ke Inbox.\n")
        return row, mailed

    # ---- lecturer decisions (a lecturer can only see and change their own records)
    def for_lecturer(self, lid):
        return self.store.select("submissions", {"lecturer_id": lid})

    def _own(self, lid, sid):
        r = self.store.select("submissions", {"id": sid, "lecturer_id": lid})
        if not r or not self.lecturer(lid):
            raise VerifyError("Rekod tidak dijumpai.")
        return r[0]

    def _decide(self, lid, sid, patch):
        rows = self.store.update("submissions", {"id": sid, "lecturer_id": lid, "status": "pending"},
                                 {**patch, "verified_at": iso(utcnow())})
        if not rows:
            raise VerifyError("Rekod ini sudah diproses. Muat semula senarai.")
        return rows[0]

    def approve(self, lid, sid, klass, scores, comment="", bulk=False):
        sub = self._own(lid, sid)
        if klass not in CLASSES:
            raise VerifyError("Pilih kelas kimpalan.")
        if set(scores) != set(sub["ai_scores"]) or any(isinstance(v, bool) or v not in range(6) for v in scores.values()):
            raise VerifyError("Setiap kriteria mesti diberi skor 0 hingga 5.")
        row = self._decide(lid, sid, {"status": "verified", "lecturer_class": klass, "bulk_verified": bulk,
                                      "final_scores": {k: int(scores[k]) for k in sub["ai_scores"]},
                                      "lecturer_comment": (comment or "").strip()[:1500]})
        self.log(lid, "verified", sid, bulk=bulk, changed=klass != sub["ai_class"] or row["final_scores"] != sub["ai_scores"])
        return row, self.send_decision(row)

    def reject(self, lid, sid, reason):
        self._own(lid, sid)
        reason = (reason or "").strip()[:1500]
        if not reason:
            raise VerifyError("Nyatakan sebab penolakan supaya pelajar tahu apa yang perlu dibaiki.")
        row = self._decide(lid, sid, {"status": "rejected", "reject_reason": reason})
        self.log(lid, "rejected", sid)
        return row, self.send_decision(row)

    def lecturer_name(self, lid):
        r = self.store.select("lecturers", {"id": lid})
        return r[0]["name"] if r else "-"

    def send_decision(self, row):
        """Email the result to the student (also used by the resend button)."""
        ref = row["id"][:8].upper()
        if row["status"] == "verified":
            try:
                pdf = final_pdf(row, self.store.get_image(row["image_url"]), self.lecturer_name(row["lecturer_id"]))
            except Exception as e:
                self.log("system", "pdf_failed", row["id"], error=type(e).__name__)
                return False
            t, m = total(row["final_scores"])
            extra = f"\nUlasan pensyarah: {row['lecturer_comment']}\n" if row["lecturer_comment"] else ""
            return self._mail(row["id"], "verified", row["student_email"], "AI-WELGRADE: markah anda telah disahkan",
                              f"Salam {row['student_name']},\n\nPensyarah telah mengesahkan penilaian anda.\n\nNo. rujukan: {ref}\n"
                              f"Markah muktamad: {t} / {m}\nKelas: {CLASS_NAMES[row['lecturer_class']]}\n{extra}\n"
                              "Laporan PDF muktamad dilampirkan.\n", (f"AI_Welgrade_Muktamad_{ref}.pdf", pdf))
        return self._mail(row["id"], "rejected", row["student_email"], "AI-WELGRADE: penghantaran perlu dihantar semula",
                          f"Salam {row['student_name']},\n\nPensyarah tidak dapat mengesahkan penghantaran anda (rujukan {ref}).\n\n"
                          f"Sebab: {row['reject_reason']}\n\nUntuk menghantar semula: buka {self.app_url} , ambil gambar baru mengikut "
                          "sebab di atas, tekan Run AI analysis, kemudian Hantar untuk Pengesahan Pensyarah.\n")

    # ---- daily summary
    def daily_digest(self, force=False):
        """One email per lecturer who has records waiting. Returns counts only (the GitHub log is public)."""
        today = utcnow().astimezone(MYT).replace(hour=0, minute=0, second=0, microsecond=0)
        done = set() if force else {r["detail"].get("lecturer_id") for r in
                                    self.store.select("audit_log", {"action": "digest_sent"}, {"created_at": iso(today)})}
        pending = self.store.select("submissions", {"status": "pending"})
        sent = failed = 0
        for l in self.lecturers():
            mine = [r for r in pending if r["lecturer_id"] == l["id"]]
            if not mine or l["id"] in done:
                continue
            lines = "\n".join(f"- {r['student_name']} | {r['class']} | {r['project_type'].split(' - ')[0]} | {local_text(r['created_at'])}"
                              + (" | Berulang" if r["is_duplicate"] else "") for r in mine[:30])
            more = f"\n... dan {len(mine) - 30} lagi" if len(mine) > 30 else ""
            ok = self._mail(None, "digest", l["email"], f"AI-WELGRADE: {len(mine)} penghantaran menunggu pengesahan",
                            f"Salam {l['name']},\n\n{len(mine)} penghantaran menunggu pengesahan anda:\n\n{lines}{more}\n\n"
                            f"Buka Papan Pemuka Pensyarah (pautan sekali guna, luput dalam {TOKEN_HOURS} jam):\n{self.new_link(l['id'])}\n\n"
                            "Jangan majukan email ini; pautan itu membuka akaun anda.\n")
            if ok:
                self.log("system", "digest_sent", lecturer_id=l["id"], waiting=len(mine)); sent += 1
            else:
                failed += 1
        old = iso(utcnow() - timedelta(days=30))
        for t in self.store.select("login_tokens"):
            if t["expires_at"] < old:
                self.store.delete("login_tokens", {"id": t["id"]})
        return {"pending": len(pending), "sent": sent, "failed": failed}

    # ---- admin
    def delete_submission(self, sid):
        """PDPA: remove one student's record and photo. The audit line keeps no personal data."""
        r = self.store.select("submissions", {"id": sid})
        if not r:
            raise VerifyError("Rekod tidak dijumpai.")
        self.store.delete_image(r[0]["image_url"])
        self.store.delete("submissions", {"id": sid})
        self.log("admin", "submission_deleted", sid)

    def dataset_zip(self):
        """Verified photos whose students agreed, in the same layout as the app's retraining pack."""
        buf, rows = io.BytesIO(), ["file,instructor_label,ai_class,model_class,confidence"]
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for r in self.store.select("submissions", {"status": "verified", "consent_dataset": True}):
                n = f"{r['lecturer_class']}/weld_{r['id'][:8]}.jpg"
                z.writestr(n, self.store.get_image(r["image_url"]))
                rows.append(f"{n},{r['lecturer_class']},{r['ai_class']},{CLASS_NAMES[r['ai_class']]},{r['ai_confidence']}")
            z.writestr("labels.csv", "\n".join(rows) + "\n")
        return buf.getvalue(), len(rows) - 1


# ---------------------------------------------------------------- model validation figures
def analytics(rows):
    """AI compared with the lecturer on verified records."""
    rows = [r for r in rows if r["status"] == "verified"]
    n = len(rows)
    if not n:
        return None
    cm = [[sum(r["lecturer_class"] == t and r["ai_class"] == p for r in rows) for p in CLASSES] for t in CLASSES]
    per = []
    for i, c in enumerate(CLASSES):
        tp, said, true = cm[i][i], sum(cm[t][i] for t in range(3)), sum(cm[i])
        pr, rc = tp / said if said else None, tp / true if true else None
        per.append({"class": c, "n": true, "precision": pr, "recall": rc,
                    "f1": 2 * tp / (said + true) if said + true else None})
    errs = {}
    for r in rows:
        for k, v in r["ai_scores"].items():
            errs.setdefault(k, []).append(abs(r["final_scores"][k] - v))
    changed = sum(r["lecturer_class"] != r["ai_class"] or r["final_scores"] != r["ai_scores"] for r in rows)
    return {"n": n, "confusion": cm, "accuracy": sum(cm[i][i] for i in range(3)) / n, "per_class": per,
            "mae": {k: sum(v) / len(v) for k, v in errs.items()}, "changed": changed / n,
            "bulk": sum(bool(r["bulk_verified"]) for r in rows)}


# ---------------------------------------------------------------- final PDF
def final_pdf(row, image_jpeg, lecturer_name):
    from PIL import Image
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    navy, grid, pale = colors.HexColor("#10233f"), colors.HexColor("#d0d7e2"), colors.HexColor("#eef4ff")
    tint = colors.HexColor({"good_weld": "#15803d", "moderate_weld": "#b45309", "bad_weld": "#b91c1c"}[row["lecturer_class"]])
    body = ParagraphStyle("B", parent=getSampleStyleSheet()["BodyText"], fontSize=10, leading=14)
    head = ParagraphStyle("H", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=navy, spaceBefore=10, spaceAfter=6)
    white = ParagraphStyle("W", parent=body, fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.white)
    P = lambda s, st=body: Paragraph(html.escape(str(s)).replace("\n", "<br/>"), st)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=30, bottomMargin=34,
                            title="AI-WELGRADE Laporan Muktamad", author="AI-WELGRADE")
    w = A4[0] - 72
    t, m = total(row["final_scores"])
    at, am = total(row["ai_scores"])
    bar = Table([[P("AI-WELGRADE: Laporan Penilaian Muktamad", white)]], colWidths=[w])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), navy), ("PADDING", (0, 0), (-1, -1), 12)]))
    info = Table([[P(a), P(b)] for a, b in (
        ("Nama pelajar", row["student_name"]), ("Kelas", row["class"]), ("Proses kimpalan", row["welding_process"]),
        ("Projek", row["project_type"]), ("No. rujukan", row["id"][:8].upper()), ("Dihantar", local_text(row["created_at"])),
        ("Disahkan oleh", lecturer_name), ("Tarikh pengesahan", local_text(row["verified_at"])))], colWidths=[130, w - 130])
    info.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, grid), ("BACKGROUND", (0, 0), (0, -1), pale),
                              ("PADDING", (0, 0), (-1, -1), 5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    verdict = Table([[P(f"DISAHKAN: {CLASS_NAMES[row['lecturer_class']]}", white),
                      P(f"{t} / {m}  ({100 * t / m:.0f}%)", ParagraphStyle("R", parent=white, alignment=2))]], colWidths=[w * .65, w * .35])
    verdict.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), tint), ("PADDING", (0, 0), (-1, -1), 10)]))
    im = Image.open(io.BytesIO(image_jpeg))
    k = min(190 / im.width, 250 / im.height)
    rows = [["Kriteria", "Skor awal AI", "Markah muktamad"]] + [
        [c, f"{row['ai_scores'][c]} / 5", f"{v} / 5"] for c, v in row["final_scores"].items()] + [["Jumlah", f"{at} / {am}", f"{t} / {m}"]]
    marks = Table(rows, colWidths=[110, 85, 105])
    marks.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), pale), ("LINEBELOW", (0, 0), (-1, -1), .5, grid),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("FONTSIZE", (0, 0), (-1, -1), 10), ("PADDING", (0, 0), (-1, -1), 6)]))
    side = Table([[RLImage(io.BytesIO(image_jpeg), im.width * k, im.height * k), marks]], colWidths=[w - 310, 310])
    side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story = [bar, Spacer(1, 12), info, Spacer(1, 12), verdict, Spacer(1, 12), side,
             P("Ulasan pensyarah", head), P(row["lecturer_comment"] or "Tiada ulasan tambahan."),
             P("Nota", head), P(f"Markah muktamad ditentukan oleh pensyarah. Penilaian awal AI: {CLASS_NAMES[row['ai_class']]}, "
                                f"keyakinan {row['ai_confidence']:.1f}% ({row['app_version']}). Pemeriksaan ini visual dan luaran sahaja; "
                                "ia tidak menilai penembusan dalaman atau kekuatan kimpalan.")]
    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------- settings
def dev_folder():
    """Laptop data folder (automatic tests point AIW_VERIFY_DEV_DIR at a temporary one)."""
    return Path(os.environ.get("AIW_VERIFY_DEV_DIR") or Path(__file__).parent / "verify_dev_data")


def build(cfg, dev_folder=None):
    """cfg: settings from st.secrets["verify"] or environment variables. None = verification is switched off."""
    if cfg.get("supabase_url") and cfg.get("supabase_key") and cfg.get("gmail_user") and cfg.get("gmail_app_password"):
        return Verify(SupabaseStore(cfg["supabase_url"], cfg["supabase_key"], cfg.get("bucket") or "welds"),
                      Mailer(cfg["gmail_user"], cfg["gmail_app_password"].replace(" ", "")),
                      cfg.get("app_url") or "https://ai-welgrade-2.streamlit.app", cfg.get("admin_password_hash"))
    if dev_folder:
        d = Path(dev_folder)
        return Verify(LocalStore(d), Mailer(outbox=d / "outbox"), cfg.get("app_url") or "http://localhost:8501",
                      cfg.get("admin_password_hash"))
    return None

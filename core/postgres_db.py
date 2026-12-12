import os
import re
import json
import queue
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

from urllib.parse import urlparse, unquote

load_dotenv()

_db_url = os.getenv("DATABASE_URL", "").strip()
_parsed_url = urlparse(_db_url) if _db_url else None

# PostgreSQL credentials from environment (PG_*, POSTGRES_*, DB_*, or DATABASE_URL)
DB_HOST = os.getenv("PG_HOST") or os.getenv("POSTGRES_HOST") or os.getenv("DB_HOST") or (_parsed_url.hostname if _parsed_url and _parsed_url.hostname else "localhost")
DB_PORT = int(os.getenv("PG_PORT") or os.getenv("POSTGRES_PORT") or os.getenv("DB_PORT") or (_parsed_url.port if _parsed_url and _parsed_url.port else 5432))
DB_USER = os.getenv("PG_USER") or os.getenv("POSTGRES_USER") or os.getenv("DB_USER") or (unquote(_parsed_url.username) if _parsed_url and _parsed_url.username else "postgres")
DB_PASSWORD = os.getenv("PG_PASSWORD") or os.getenv("POSTGRES_PASSWORD") or os.getenv("DB_PASSWORD") or (unquote(_parsed_url.password) if _parsed_url and _parsed_url.password else "postgres")
DB_DATABASE = os.getenv("PG_DATABASE") or os.getenv("POSTGRES_DATABASE") or os.getenv("DB_NAME") or (_parsed_url.path.lstrip("/") if _parsed_url and _parsed_url.path else "smart_attendance")
DB_POOL_SIZE = max(1, int(os.getenv("PG_POOL_SIZE", 5)))

_pg_connected = False
_last_attempt = 0
_attempt_failed = False
_conn_pool = queue.LifoQueue(maxsize=DB_POOL_SIZE)


def _new_raw_connection(dbname=None):
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        dbname=dbname or DB_DATABASE,
        connect_timeout=5,
        cursor_factory=RealDictCursor
    )
    conn.autocommit = True
    return conn


def _ensure_database_exists():
    """Create the target PostgreSQL database automatically if it does not exist."""
    admin_conn = None
    try:
        admin_conn = _new_raw_connection(dbname="postgres")
        with admin_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_DATABASE,))
            if not cur.fetchone():
                safe_db = DB_DATABASE.replace('"', '""')
                cur.execute(f'CREATE DATABASE "{safe_db}"')
                print(f"[OK] Created PostgreSQL database '{DB_DATABASE}'.")
    finally:
        if admin_conn:
            try:
                admin_conn.close()
            except Exception:
                pass


def init_pg_pool():
    global _pg_connected, _last_attempt, _attempt_failed
    import time
    now = time.time()
    if _attempt_failed and (now - _last_attempt) < 60:
        return None
    _last_attempt = now
    conn = None
    try:
        try:
            conn = _new_raw_connection()
        except psycopg2.OperationalError as op_err:
            if "does not exist" in str(op_err).lower():
                _ensure_database_exists()
                conn = _new_raw_connection()
            else:
                raise
        _pg_connected = True
        _attempt_failed = False
        print(f"[OK] PostgreSQL Connection Pool Initialized ({DB_USER}@{DB_HOST}:{DB_PORT}/{DB_DATABASE}, max={DB_POOL_SIZE}).")
        create_tables_if_not_exist(conn)
        release_connection(conn)
        return True
    except Exception as e:
        if conn:
            try:
                conn.close()
            except Exception:
                pass
        _attempt_failed = True
        _pg_connected = False
        print(f"[WARN] PostgreSQL Offline: {e}")
        return None


def is_pg_ready():
    return _pg_connected


def get_connection(safe=False):
    while True:
        try:
            conn = _conn_pool.get_nowait()
        except queue.Empty:
            break
        try:
            if conn.closed:
                continue
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            return conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass

    try:
        return _new_raw_connection()
    except Exception as e:
        if safe:
            return None
        raise ConnectionError(f"PostgreSQL connection error: {e}")


def release_connection(conn):
    if not conn:
        return
    try:
        if conn.closed:
            return
        _conn_pool.put_nowait(conn)
    except queue.Full:
        try:
            conn.close()
        except Exception:
            pass
    except Exception:
        try:
            conn.close()
        except Exception:
            pass


def create_tables_if_not_exist(conn=None):
    close_after = False
    if conn is None:
        conn = get_connection(safe=True)
        close_after = True
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            # 1. Employees table (name is NOT unique so identical-name employees stay independent)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id SERIAL PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                avg_embedding BYTEA,
                registration_date VARCHAR(50),
                group_name VARCHAR(100) DEFAULT 'Default',
                school_college VARCHAR(255) DEFAULT '',
                ecn_code VARCHAR(50) DEFAULT '',
                is_active INTEGER DEFAULT 1,
                leave_date VARCHAR(50),
                emp_id INTEGER,
                device_id VARCHAR(100) DEFAULT 'DEVICE-01',
                branch VARCHAR(255) DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            cur.execute("ALTER TABLE employees ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_name ON employees (name);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_group ON employees (group_name);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_school ON employees (school_college);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_active ON employees (is_active);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_ecn ON employees (ecn_code);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_emp_pocket_id ON employees (emp_id);")

            # 2. Groups table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS groups (
                id SERIAL PRIMARY KEY,
                group_name VARCHAR(100) NOT NULL,
                shift_in VARCHAR(20) DEFAULT '09:00',
                shift_out VARCHAR(20) DEFAULT '18:00',
                lunch_in VARCHAR(20) DEFAULT '13:00',
                lunch_out VARCHAR(20) DEFAULT '14:00',
                expected_hours VARCHAR(20) DEFAULT '8',
                ecn_code VARCHAR(50) DEFAULT '',
                school_college VARCHAR(255) DEFAULT '',
                UNIQUE (group_name, school_college)
            );
            """)

            # 3. Attendance table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                date VARCHAR(50) PRIMARY KEY,
                attendance JSONB NOT NULL DEFAULT '{}'::jsonb
            );
            """)

            # 4. Users table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL DEFAULT '',
                name VARCHAR(255) DEFAULT '',
                role VARCHAR(50) DEFAULT 'admin',
                school_college VARCHAR(255) DEFAULT '',
                email VARCHAR(255) DEFAULT '',
                status VARCHAR(20) DEFAULT 'active',
                api_key VARCHAR(255) DEFAULT '',
                api_key_created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                allowed_apis TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_users_api_key ON users (api_key);")

            # 5. Recipients table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS recipients (
                id SERIAL PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                name VARCHAR(255) DEFAULT ''
            );
            """)

            # 6. Holidays table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS holidays (
                date VARCHAR(50) PRIMARY KEY,
                name VARCHAR(255) DEFAULT ''
            );
            """)

            # 7. Trusted Scanner Device-to-Branch & Unique IMEI Registry
            cur.execute("""
            CREATE TABLE IF NOT EXISTS devices (
                device_id VARCHAR(100) PRIMARY KEY,
                imei VARCHAR(50),
                device_name VARCHAR(255) DEFAULT '',
                branch VARCHAR(255) NOT NULL,
                is_active INTEGER DEFAULT 1,
                updated_by VARCHAR(255) DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            cur.execute("ALTER TABLE devices ADD COLUMN IF NOT EXISTS imei VARCHAR(50);")
            cur.execute("ALTER TABLE devices ADD COLUMN IF NOT EXISTS device_name VARCHAR(255) DEFAULT '';")
            cur.execute("ALTER TABLE devices ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;")
            cur.execute("UPDATE devices SET imei = NULL WHERE imei IS NOT NULL AND TRIM(imei) = '';")
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_devices_imei_unique ON devices (UPPER(TRIM(imei))) WHERE imei IS NOT NULL AND TRIM(imei) <> '';")

            # 8. System-wide Audit Logs (all scan, branch, auth, employee, device & admin movements)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                event_type VARCHAR(80) NOT NULL,
                category VARCHAR(50) NOT NULL DEFAULT 'SYSTEM',
                action VARCHAR(120) NOT NULL,
                status VARCHAR(30) NOT NULL DEFAULT 'SUCCESS',
                actor_username VARCHAR(150) DEFAULT '',
                actor_role VARCHAR(50) DEFAULT '',
                emp_id VARCHAR(60) DEFAULT '',
                emp_name VARCHAR(255) DEFAULT '',
                branch VARCHAR(255) DEFAULT '',
                device_id VARCHAR(100) DEFAULT '',
                ip_address VARCHAR(64) DEFAULT '',
                endpoint VARCHAR(160) DEFAULT '',
                http_method VARCHAR(16) DEFAULT '',
                message TEXT DEFAULT '',
                details JSONB NOT NULL DEFAULT '{}'::jsonb
            );
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_created_at ON audit_logs (created_at DESC);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_category ON audit_logs (category);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_logs (status);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_emp_id ON audit_logs (emp_id);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_branch ON audit_logs (branch);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_device ON audit_logs (device_id);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_event_type ON audit_logs (event_type);")

            # Default Group
            cur.execute("""
            INSERT INTO groups (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, school_college)
            VALUES ('Default', '09:00', '18:00', '13:00', '14:00', '8', 'megascale')
            ON CONFLICT (group_name, school_college) DO NOTHING
            """)

            # Default Superadmin
            from werkzeug.security import generate_password_hash
            default_super_hash = generate_password_hash("superadmin123")
            cur.execute("""
            INSERT INTO users (username, password_hash, name, role, school_college, email, status)
            VALUES ('superadmin', %s, 'Super Administrator', 'superadmin', 'All Organizations', 'superadmin@vibeid.local', 'active')
            ON CONFLICT (username) DO NOTHING
            """, (default_super_hash,))

            # Backfill API keys
            import secrets, re
            cur.execute("SELECT id, username, school_college FROM users WHERE api_key IS NULL OR api_key = ''")
            users_without_key = cur.fetchall()
            for u in users_without_key:
                u_id = u["id"]
                u_name = u["username"]
                u_school = u.get("school_college")
                clean_sc = re.sub(r'[^a-zA-Z0-9]', '', (u_school or u_name).lower()) or 'corp'
                new_key = f"msk_live_{clean_sc}_{secrets.token_hex(16)}"
                cur.execute("UPDATE users SET api_key = %s WHERE id = %s", (new_key, u_id))

            print("[OK] PostgreSQL Tables Verified and Ready.")
    except Exception as e:
        print(f"[WARN] PostgreSQL table init warning: {e}")
    finally:
        if close_after:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# DATA ACCESS & DOCUMENT-STYLE ADAPTER HELPER LAYER
# ─────────────────────────────────────────────────────────────────────────────

def split_mongo_path(path: str) -> list:
    if path.startswith("attendance."):
        rest = path[len("attendance."):]
        known_leaf_fields = {
            "name", "emp_id", "IN", "OUT", "LUNCH_IN", "LUNCH_OUT", "history",
            "total_work", "total_work_live", "status_type", "missing_info",
            "shift_total", "time_short", "group_rules", "shift_in", "source",
            "ecn_code", "group_name", "school_college", "present", "half_day",
            "is_leave", "leave_type", "leave_reason", "calculated", "reason", "date"
        }
        for field in known_leaf_fields:
            if rest.endswith("." + field):
                emp_key = rest[:-(len(field) + 1)]
                return ["attendance", emp_key, field]
        return ["attendance", rest]
    return path.split(".")


def apply_json_dict_update(doc: dict, update_spec: dict) -> dict:
    for op, spec in update_spec.items():
        if op == "$set":
            for path, val in spec.items():
                parts = split_mongo_path(path)
                curr = doc
                for p in parts[:-1]:
                    if p not in curr or not isinstance(curr[p], dict):
                        curr[p] = {}
                    curr = curr[p]
                curr[parts[-1]] = val
        elif op == "$push":
            for path, val in spec.items():
                parts = split_mongo_path(path)
                curr = doc
                for p in parts[:-1]:
                    if p not in curr or not isinstance(curr[p], dict):
                        curr[p] = {}
                    curr = curr[p]
                if parts[-1] not in curr or not isinstance(curr[parts[-1]], list):
                    curr[parts[-1]] = []
                curr[parts[-1]].append(val)
        elif op == "$unset":
            for path in spec:
                parts = split_mongo_path(path)
                curr = doc
                for p in parts[:-1]:
                    if p not in curr or not isinstance(curr[p], dict):
                        break
                    curr = curr[p]
                else:
                    curr.pop(parts[-1], None)
    return doc


class PGCursor(list):
    """List subclass supporting .sort(...) method chaining."""
    def sort(self, key_or_list, direction=1):
        if isinstance(key_or_list, list):
            for field, order in reversed(key_or_list):
                rev = (order == -1)
                super().sort(key=lambda x: (x.get(field) is None, x.get(field)), reverse=rev)
        elif isinstance(key_or_list, str):
            rev = (direction == -1)
            super().sort(key=lambda x: (x.get(key_or_list) is None, x.get(key_or_list)), reverse=rev)
        return self


def _normalize_emp_row(row):
    if not row:
        return None
    d = dict(row)
    d["_id"] = d.get("id")
    if d.get("avg_embedding") is not None:
        d["avg_embedding"] = bytes(d["avg_embedding"])
    upd = d.get("updated_at")
    if upd is not None and hasattr(upd, "isoformat"):
        d["updated_at"] = upd.isoformat(sep=" ", timespec="seconds")
    elif upd is None:
        d["updated_at"] = ""
    return d


# ─────────────────────────────────────────────────────────────────────────────
# 1. ATTENDANCE COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGAttendanceCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        date_val = filter_spec.get("date")
        if not date_val:
            return None
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT date, attendance FROM attendance WHERE date = %s", (str(date_val),))
                row = cur.fetchone()
                if not row:
                    return None
                att = row["attendance"]
                if isinstance(att, str):
                    try:
                        att = json.loads(att)
                    except Exception:
                        att = {}
                return {"date": row["date"], "attendance": att or {}}
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                if filter_spec and "date" in filter_spec and isinstance(filter_spec["date"], dict):
                    cond = filter_spec["date"]
                    gte = cond.get("$gte")
                    lte = cond.get("$lte")
                    if gte and lte:
                        cur.execute("SELECT date, attendance FROM attendance WHERE date >= %s AND date <= %s ORDER BY date ASC", (str(gte), str(lte)))
                    elif gte:
                        cur.execute("SELECT date, attendance FROM attendance WHERE date >= %s ORDER BY date ASC", (str(gte),))
                    elif lte:
                        cur.execute("SELECT date, attendance FROM attendance WHERE date <= %s ORDER BY date ASC", (str(lte),))
                    else:
                        cur.execute("SELECT date, attendance FROM attendance ORDER BY date ASC")
                elif filter_spec:
                    emp_key = None
                    for k in filter_spec:
                        if k.startswith("attendance.") and isinstance(filter_spec[k], dict) and filter_spec[k].get("$exists"):
                            emp_key = k[len("attendance."):]
                            break
                    if emp_key:
                        cur.execute("SELECT date, attendance FROM attendance WHERE attendance ? %s ORDER BY date ASC", (emp_key,))
                    else:
                        cur.execute("SELECT date, attendance FROM attendance ORDER BY date ASC")
                else:
                    cur.execute("SELECT date, attendance FROM attendance ORDER BY date ASC")

                rows = cur.fetchall()
                results = []
                for r in rows:
                    att = r["attendance"]
                    if isinstance(att, str):
                        try:
                            att = json.loads(att)
                        except Exception:
                            att = {}
                    results.append({"_id": r["date"], "date": r["date"], "attendance": att or {}})
                return PGCursor(results)
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        date_val = doc.get("date")
        attendance = doc.get("attendance", {})
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO attendance (date, attendance) VALUES (%s, %s::jsonb)
                    ON CONFLICT (date) DO UPDATE SET attendance = EXCLUDED.attendance
                """, (str(date_val), json.dumps(attendance)))
        finally:
            release_connection(conn)

    def update_one(self, filter_spec, update_spec, upsert=False):
        date_val = filter_spec.get("date")
        if not date_val:
            return
        conn = get_connection(safe=True)
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT attendance FROM attendance WHERE date = %s", (str(date_val),))
                row = cur.fetchone()
                if row:
                    att_data = row["attendance"]
                    curr_att = json.loads(att_data) if isinstance(att_data, str) else (att_data or {})
                else:
                    if not upsert:
                        return
                    curr_att = {}

                full_doc = {"date": str(date_val), "attendance": curr_att}
                apply_json_dict_update(full_doc, update_spec)
                new_att = full_doc.get("attendance", {})

                cur.execute("""
                    INSERT INTO attendance (date, attendance) VALUES (%s, %s::jsonb)
                    ON CONFLICT (date) DO UPDATE SET attendance = EXCLUDED.attendance
                """, (str(date_val), json.dumps(new_att)))
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        date_val = filter_spec.get("date")
        if not date_val:
            return
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM attendance WHERE date = %s", (str(date_val),))
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 2. GROUPS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGGroupsCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        group_name = filter_spec.get("group_name")
        if not group_name:
            return None
        sc = filter_spec.get("school_college")
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                if sc and str(sc).strip():
                    cur.execute("SELECT * FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(group_name), str(sc).strip()))
                    row = cur.fetchone()
                    if row:
                        d = dict(row)
                        d["_id"] = d.get("id")
                        return d
                cur.execute("SELECT * FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) ORDER BY id ASC LIMIT 1", (str(group_name),))
                row = cur.fetchone()
                if not row:
                    return None
                d = dict(row)
                d["_id"] = d.get("id")
                return d
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                sc = None
                if filter_spec:
                    if "school_college" in filter_spec:
                        sc_val = filter_spec["school_college"]
                        sc = sc_val.pattern.strip('^$') if hasattr(sc_val, 'pattern') else str(sc_val)
                    elif "$or" in filter_spec:
                        for cond in filter_spec.get("$or", []):
                            if "school_college" in cond:
                                sc_val = cond["school_college"]
                                sc = sc_val.pattern.strip('^$') if hasattr(sc_val, 'pattern') else str(sc_val)
                                break

                if sc and sc.lower().strip() not in ["", "all", "all organizations", "all companies", "all companies (combined)", "none"]:
                    cur.execute("SELECT * FROM groups WHERE LOWER(TRIM(school_college)) = LOWER(TRIM(%s)) ORDER BY id ASC", (sc.strip(),))
                else:
                    cur.execute("SELECT * FROM groups ORDER BY id ASC")
                rows = cur.fetchall()
                results = []
                for r in rows:
                    d = dict(r)
                    d["_id"] = d.get("id")
                    results.append(d)
                return PGCursor(results)
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO groups (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, ecn_code, school_college)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (group_name, school_college) DO UPDATE SET
                        shift_in = EXCLUDED.shift_in,
                        shift_out = EXCLUDED.shift_out,
                        lunch_in = EXCLUDED.lunch_in,
                        lunch_out = EXCLUDED.lunch_out,
                        expected_hours = EXCLUDED.expected_hours,
                        ecn_code = EXCLUDED.ecn_code
                """, (
                    doc.get("group_name"),
                    doc.get("shift_in", "09:00"),
                    doc.get("shift_out", "18:00"),
                    doc.get("lunch_in", "13:00"),
                    doc.get("lunch_out", "14:00"),
                    str(doc.get("expected_hours", "8")),
                    doc.get("ecn_code", ""),
                    (doc.get("school_college") or "").strip()
                ))
        finally:
            release_connection(conn)

    def update_one(self, filter_spec, update_spec, upsert=False):
        group_name = filter_spec.get("group_name")
        data = update_spec.get("$set", update_spec)
        sc = filter_spec.get("school_college") or data.get("school_college") or ""
        sc = str(sc).strip()
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO groups (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, ecn_code, school_college)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (group_name, school_college) DO UPDATE SET
                        shift_in = COALESCE(EXCLUDED.shift_in, groups.shift_in),
                        shift_out = COALESCE(EXCLUDED.shift_out, groups.shift_out),
                        lunch_in = COALESCE(EXCLUDED.lunch_in, groups.lunch_in),
                        lunch_out = COALESCE(EXCLUDED.lunch_out, groups.lunch_out),
                        expected_hours = COALESCE(EXCLUDED.expected_hours, groups.expected_hours),
                        ecn_code = COALESCE(EXCLUDED.ecn_code, groups.ecn_code)
                """, (
                    group_name,
                    data.get("shift_in"),
                    data.get("shift_out"),
                    data.get("lunch_in"),
                    data.get("lunch_out"),
                    str(data.get("expected_hours", "8")) if "expected_hours" in data else None,
                    data.get("ecn_code"),
                    sc
                ))
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                group_name = filter_spec.get("group_name")
                sc = filter_spec.get("school_college")
                if group_name and sc:
                    cur.execute("DELETE FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(group_name), str(sc).strip()))
                elif group_name:
                    cur.execute("DELETE FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s))", (str(group_name),))
                elif sc:
                    cur.execute("DELETE FROM groups WHERE LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(sc).strip(),))
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 3. EMPLOYEES COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGEmployeesCollection:
    def count_documents(self, filter_spec=None):
        conn = get_connection(safe=True)
        if not conn:
            return 0
        try:
            with conn.cursor() as cur:
                if not filter_spec:
                    cur.execute("SELECT COUNT(*) AS cnt FROM employees")
                elif "is_active" in filter_spec:
                    cur.execute("SELECT COUNT(*) AS cnt FROM employees WHERE is_active = %s", (int(filter_spec["is_active"]),))
                else:
                    cur.execute("SELECT COUNT(*) AS cnt FROM employees")
                row = cur.fetchone()
                return row["cnt"] if row else 0
        finally:
            release_connection(conn)

    def find_one(self, filter_spec=None, projection=None):
        if not filter_spec:
            return None
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                if "id" in filter_spec and filter_spec["id"] is not None:
                    cur.execute("SELECT * FROM employees WHERE id = %s LIMIT 1", (int(filter_spec["id"]),))
                elif "_id" in filter_spec and filter_spec["_id"] is not None:
                    cur.execute("SELECT * FROM employees WHERE id = %s LIMIT 1", (int(filter_spec["_id"]),))
                elif "ecn_code" in filter_spec and filter_spec["ecn_code"]:
                    cur.execute("SELECT * FROM employees WHERE UPPER(TRIM(ecn_code)) = UPPER(TRIM(%s)) LIMIT 1", (str(filter_spec["ecn_code"]),))
                elif "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                    emp_s = str(filter_spec["emp_id"]).strip()
                    if not emp_s.isdigit():
                        return None
                    cur.execute("SELECT * FROM employees WHERE emp_id = %s LIMIT 1", (int(emp_s),))
                elif "name" in filter_spec:
                    cur.execute("SELECT * FROM employees WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s)) LIMIT 1", (str(filter_spec["name"]),))
                else:
                    return None
                return _normalize_emp_row(cur.fetchone())
        finally:
            release_connection(conn)

    def find_all_by_emp_id(self, emp_id):
        """Return employee records matching exact emp_id for strict uniqueness verification."""
        if emp_id is None or str(emp_id).strip() == "":
            return []
        emp_str = str(emp_id).strip()
        if not emp_str.isdigit():
            return []
        conn = get_connection(safe=True)
        if not conn:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM employees WHERE emp_id = %s ORDER BY (avg_embedding IS NOT NULL) DESC, id ASC LIMIT 10", (int(emp_str),))
                rows = cur.fetchall() or []
                return [_normalize_emp_row(r) for r in rows]
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                where_clauses = []
                params = []
                if filter_spec:
                    if "group_name" in filter_spec:
                        where_clauses.append("group_name = %s")
                        params.append(filter_spec["group_name"])
                    if "school_college" in filter_spec:
                        sc_val = filter_spec["school_college"]
                        if hasattr(sc_val, 'pattern'):
                            where_clauses.append("LOWER(TRIM(school_college)) = LOWER(TRIM(%s))")
                            params.append(sc_val.pattern.strip('^$'))
                        else:
                            where_clauses.append("LOWER(TRIM(school_college)) = LOWER(TRIM(%s))")
                            params.append(str(sc_val))
                    if "is_active" in filter_spec:
                        where_clauses.append("is_active = %s")
                        params.append(int(filter_spec["is_active"]))
                    if "ecn_code" in filter_spec and isinstance(filter_spec["ecn_code"], dict):
                        where_clauses.append("ecn_code IS NOT NULL AND ecn_code != ''")
                    if "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                        where_clauses.append("emp_id = %s")
                        params.append(int(filter_spec["emp_id"]))

                where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                sql = f"SELECT * FROM employees {where_sql} ORDER BY id ASC"
                cur.execute(sql, params)
                rows = cur.fetchall()
                results = []
                for r in rows:
                    d = _normalize_emp_row(r)
                    if projection and projection.get("avg_embedding") == 0:
                        d.pop("avg_embedding", None)
                    results.append(d)
                return PGCursor(results)
        finally:
            release_connection(conn)

    def update_one(self, filter_spec, update_spec, upsert=False):
        data = update_spec.get("$set", update_spec)
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                set_clauses = []
                params = []
                for k, v in data.items():
                    if k in ["name", "group_name", "school_college", "ecn_code", "is_active", "leave_date", "registration_date", "emp_id", "device_id", "branch"]:
                        set_clauses.append(f"{k} = %s")
                        params.append(v)
                    elif k == "avg_embedding":
                        set_clauses.append("avg_embedding = %s")
                        b_val = bytes(v) if (hasattr(v, '__bytes__') or type(v).__name__ == 'Binary') else v
                        params.append(psycopg2.Binary(b_val) if b_val is not None else None)

                if not set_clauses:
                    return

                if "id" in filter_spec and filter_spec["id"] is not None:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["id"]))
                elif "_id" in filter_spec and filter_spec["_id"] is not None:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["_id"]))
                elif "ecn_code" in filter_spec and filter_spec["ecn_code"]:
                    where_clause = "UPPER(TRIM(ecn_code)) = UPPER(TRIM(%s))"
                    params.append(str(filter_spec["ecn_code"]))
                elif "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                    where_clause = "emp_id = %s"
                    params.append(int(filter_spec["emp_id"]))
                elif "name" in filter_spec:
                    where_clause = "LOWER(TRIM(name)) = LOWER(TRIM(%s))"
                    params.append(str(filter_spec["name"]))
                else:
                    return

                where_param = params[-1]
                cur.execute(f"SELECT id FROM employees WHERE {where_clause} LIMIT 1", (where_param,))
                exists_row = cur.fetchone()
                if exists_row:
                    set_clauses.append("updated_at = CURRENT_TIMESTAMP")
                    sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_clause}"
                    cur.execute(sql, params)
                elif upsert:
                    name_val = filter_spec.get("name") or data.get("name")
                    raw_emb = data.get("avg_embedding")
                    b_emb = bytes(raw_emb) if (hasattr(raw_emb, '__bytes__') or type(raw_emb).__name__ == 'Binary') else raw_emb
                    cur.execute("""
                        INSERT INTO employees (name, avg_embedding, registration_date, group_name, school_college, ecn_code, is_active, leave_date, emp_id, device_id, branch, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                    """, (
                        name_val,
                        psycopg2.Binary(b_emb) if b_emb is not None else None,
                        data.get("registration_date"),
                        data.get("group_name", "Default"),
                        data.get("school_college", ""),
                        data.get("ecn_code", ""),
                        data.get("is_active", 1),
                        data.get("leave_date"),
                        data.get("emp_id"),
                        data.get("device_id", "DEVICE-01"),
                        data.get("branch", "")
                    ))
        finally:
            release_connection(conn)

    def update_many(self, filter_spec, update_spec):
        data = update_spec.get("$set", update_spec)
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                set_clauses = []
                params = []
                for k, v in data.items():
                    if k in ["name", "group_name", "school_college", "ecn_code", "is_active", "leave_date"]:
                        set_clauses.append(f"{k} = %s")
                        params.append(v)
                if not set_clauses:
                    return
                where_clauses = []
                if "group_name" in filter_spec:
                    where_clauses.append("group_name = %s")
                    params.append(filter_spec["group_name"])

                where_sql = " AND ".join(where_clauses) if where_clauses else "TRUE"
                set_clauses.append("updated_at = CURRENT_TIMESTAMP")
                sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_sql}"
                cur.execute(sql, params)
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec, hard=False):
        """Soft-delete employee (is_active = 0) by default; hard=True only for explicit cleanup."""
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if hard:
                    if "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                        cur.execute("DELETE FROM employees WHERE emp_id = %s", (int(filter_spec["emp_id"]),))
                    elif "name" in filter_spec:
                        cur.execute("DELETE FROM employees WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))", (str(filter_spec["name"]),))
                    elif "_id" in filter_spec or "id" in filter_spec:
                        emp_id = filter_spec.get("_id") or filter_spec.get("id")
                        cur.execute("DELETE FROM employees WHERE id = %s", (int(emp_id),))
                    return

                if "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                    cur.execute(
                        "UPDATE employees SET is_active = 0, leave_date = COALESCE(leave_date, CURRENT_DATE::text), updated_at = CURRENT_TIMESTAMP WHERE emp_id = %s",
                        (int(filter_spec["emp_id"]),)
                    )
                elif "name" in filter_spec:
                    cur.execute(
                        "UPDATE employees SET is_active = 0, leave_date = COALESCE(leave_date, CURRENT_DATE::text), updated_at = CURRENT_TIMESTAMP WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))",
                        (str(filter_spec["name"]),)
                    )
                elif "_id" in filter_spec or "id" in filter_spec:
                    emp_id = filter_spec.get("_id") or filter_spec.get("id")
                    cur.execute(
                        "UPDATE employees SET is_active = 0, leave_date = COALESCE(leave_date, CURRENT_DATE::text), updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                        (int(emp_id),)
                    )
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 4. USERS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGUsersCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "username" in filter_spec:
                    u_val = filter_spec["username"]
                    if isinstance(u_val, dict) and "$in" in u_val:
                        in_list = [str(x).strip().lower() for x in u_val["$in"]]
                        placeholders = ', '.join(['%s'] * len(in_list))
                        cur.execute(f"SELECT * FROM users WHERE LOWER(TRIM(username)) IN ({placeholders}) ORDER BY id ASC LIMIT 1", in_list)
                    elif isinstance(u_val, (list, tuple)):
                        placeholders = ', '.join(['%s'] * len(u_val))
                        cur.execute(f"SELECT * FROM users WHERE LOWER(TRIM(username)) IN ({placeholders}) ORDER BY id ASC LIMIT 1", [str(x).strip().lower() for x in u_val])
                    else:
                        cur.execute("SELECT * FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM(%s)) LIMIT 1", (str(u_val),))
                elif "_id" in filter_spec or "id" in filter_spec:
                    u_id = filter_spec.get("_id") or filter_spec.get("id")
                    cur.execute("SELECT * FROM users WHERE id = %s LIMIT 1", (int(u_id),))
                elif "api_key" in filter_spec:
                    k_val = str(filter_spec["api_key"]).strip()
                    cur.execute("SELECT * FROM users WHERE api_key = %s AND status = 'active' LIMIT 1", (k_val,))
                elif "role" in filter_spec:
                    cur.execute("SELECT * FROM users WHERE role = %s ORDER BY id ASC LIMIT 1", (str(filter_spec["role"]),))
                elif "school_college" in filter_spec:
                    sc_val = str(filter_spec["school_college"]).strip()
                    cur.execute("SELECT * FROM users WHERE LOWER(TRIM(school_college)) = LOWER(TRIM(%s)) AND status = 'active' ORDER BY id ASC LIMIT 1", (sc_val,))
                else:
                    cur.execute("SELECT * FROM users ORDER BY id ASC LIMIT 1")
                row = cur.fetchone()
                if not row:
                    return None
                d = dict(row)
                d["_id"] = d.get("id")
                return d
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                sql = "SELECT * FROM users WHERE TRUE"
                params = []
                if filter_spec and "school_college" in filter_spec:
                    sql += " AND school_college IS NOT NULL AND school_college != ''"
                sql += " ORDER BY id ASC"
                cur.execute(sql, params)
                rows = cur.fetchall()
                results = []
                for r in rows:
                    d = dict(r)
                    d["_id"] = d.get("id")
                    if projection and projection.get("password_hash") == 0:
                        d.pop("password_hash", None)
                    if projection and projection.get("_id") == 0:
                        d.pop("_id", None)
                    if hasattr(d.get("created_at"), "strftime"):
                        d["created_at"] = d["created_at"].strftime("%Y-%m-%d %H:%M:%S")
                    results.append(d)
                return PGCursor(results)
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                api_key = doc.get("api_key") or ""
                if not api_key:
                    import secrets, re
                    sc = doc.get("school_college") or doc.get("username") or "corp"
                    clean_sc = re.sub(r'[^a-zA-Z0-9]', '', sc.lower()) or "corp"
                    api_key = f"msk_live_{clean_sc}_{secrets.token_hex(16)}"
                    doc["api_key"] = api_key

                allowed_apis = doc.get("allowed_apis", "*")
                if isinstance(allowed_apis, (list, tuple)):
                    allowed_apis = ','.join(allowed_apis)
                elif not allowed_apis:
                    allowed_apis = '*'

                cur.execute("""
                    INSERT INTO users (username, password_hash, name, role, school_college, email, status, api_key, allowed_apis)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (username) DO UPDATE SET
                        password_hash = CASE WHEN EXCLUDED.password_hash != '' THEN EXCLUDED.password_hash ELSE users.password_hash END,
                        name = EXCLUDED.name,
                        role = EXCLUDED.role,
                        school_college = EXCLUDED.school_college,
                        email = EXCLUDED.email,
                        status = EXCLUDED.status,
                        api_key = COALESCE(NULLIF(EXCLUDED.api_key, ''), users.api_key),
                        allowed_apis = COALESCE(NULLIF(EXCLUDED.allowed_apis, ''), users.allowed_apis)
                """, (
                    doc.get("username"),
                    doc.get("password_hash") or "",
                    doc.get("name") or "",
                    doc.get("role", "admin"),
                    doc.get("school_college") or "",
                    doc.get("email") or "",
                    doc.get("status", "active"),
                    api_key,
                    allowed_apis
                ))
        finally:
            release_connection(conn)

    def update_one(self, filter_spec, update_spec, upsert=False):
        data = update_spec.get("$set", update_spec)
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                set_clauses = []
                params = []
                for k, v in data.items():
                    if k in ["name", "username", "password_hash", "role", "school_college", "status", "email", "api_key", "allowed_apis"]:
                        set_clauses.append(f"{k} = %s")
                        val = ','.join(v) if isinstance(v, (list, tuple)) else v
                        params.append(val)

                if not set_clauses:
                    return

                if "username" in filter_spec:
                    where_clause = "LOWER(TRIM(username)) = LOWER(TRIM(%s))"
                    params.append(str(filter_spec["username"]))
                elif "_id" in filter_spec:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["_id"]))
                elif "id" in filter_spec:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["id"]))
                elif "api_key" in filter_spec:
                    where_clause = "api_key = %s"
                    params.append(str(filter_spec["api_key"]))
                else:
                    return

                sql = f"UPDATE users SET {', '.join(set_clauses)} WHERE {where_clause}"
                cur.execute(sql, params)
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "username" in filter_spec:
                    cur.execute("DELETE FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM(%s))", (str(filter_spec["username"]),))
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 5. RECIPIENTS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGRecipientsCollection:
    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT email, name FROM recipients ORDER BY id ASC")
                rows = cur.fetchall()
                return PGCursor([dict(r) for r in rows])
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO recipients (email, name) VALUES (%s, %s)
                    ON CONFLICT (email) DO NOTHING
                """, (doc.get("email"), doc.get("name", "")))
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "email" in filter_spec:
                    cur.execute("DELETE FROM recipients WHERE LOWER(TRIM(email)) = LOWER(TRIM(%s))", (str(filter_spec["email"]),))
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 6. HOLIDAYS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class PGHolidaysCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        date_val = filter_spec.get("date")
        if not date_val:
            return None
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT date, name FROM holidays WHERE date = %s LIMIT 1", (str(date_val),))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor() as cur:
                if filter_spec and "date" in filter_spec and isinstance(filter_spec["date"], dict):
                    cond = filter_spec["date"]
                    cur.execute("SELECT date, name FROM holidays WHERE date >= %s AND date <= %s ORDER BY date ASC", (str(cond.get("$gte")), str(cond.get("$lte"))))
                else:
                    cur.execute("SELECT date, name FROM holidays ORDER BY date ASC")
                rows = cur.fetchall()
                return PGCursor([dict(r) for r in rows])
        finally:
            release_connection(conn)

    def update_one(self, filter_spec, update_spec, upsert=False):
        date_val = filter_spec.get("date")
        data = update_spec.get("$set", update_spec)
        name_val = data.get("name", "")
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO holidays (date, name) VALUES (%s, %s)
                    ON CONFLICT (date) DO UPDATE SET name = EXCLUDED.name
                """, (str(date_val), str(name_val)))
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "date" in filter_spec:
                    cur.execute("DELETE FROM holidays WHERE date = %s", (str(filter_spec["date"]),))
        finally:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 7. TRUSTED DEVICE-TO-BRANCH & UNIQUE IMEI REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

def normalize_imei(imei_raw):
    """Strip spaces and hyphens from an IMEI string."""
    return re.sub(r"[\s\-]+", "", str(imei_raw or "")).strip()


def validate_imei(imei_raw):
    """Validate that an IMEI consists of 14 to 16 numeric digits. Returns (clean_imei, err_msg)."""
    clean = normalize_imei(imei_raw)
    if not clean:
        return "", "IMEI number is required."
    if not re.match(r"^\d{14,16}$", clean):
        return "", "IMEI must be 14 to 16 numeric digits (standard 15-digit IMEI, e.g. 356938035643809)."
    return clean, None


def _serialize_device_row(row):
    if not row:
        return None
    d = dict(row)
    for dt_col in ("updated_at", "created_at"):
        val = d.get(dt_col)
        if val is not None and hasattr(val, "isoformat"):
            d[dt_col] = val.isoformat(sep=" ", timespec="seconds")
        elif val is None:
            d[dt_col] = ""
    d["imei"] = str(d.get("imei") or "").strip()
    d["device_name"] = str(d.get("device_name") or "").strip()
    d["branch"] = str(d.get("branch") or "").strip()
    d["updated_by"] = str(d.get("updated_by") or "").strip()
    d["is_active"] = int(d.get("is_active") if d.get("is_active") is not None else 1)
    return d


def resolve_device_identity(device_id=None, imei=None, include_inactive=False):
    """Look up a registered scanner device by device_id or unique IMEI."""
    dev = str(device_id or "").strip()
    clean_imei = normalize_imei(imei)
    if not dev and not clean_imei:
        return None
    conn = get_connection(safe=True)
    if not conn:
        return None
    try:
        active_sql = "" if include_inactive else " AND is_active = 1"
        with conn.cursor() as cur:
            if dev:
                cur.execute(
                    f"SELECT device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at "
                    f"FROM devices WHERE LOWER(TRIM(device_id)) = LOWER(TRIM(%s)){active_sql} LIMIT 1",
                    (dev,)
                )
                row = cur.fetchone()
                if row:
                    return _serialize_device_row(row)
            if clean_imei:
                cur.execute(
                    f"SELECT device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at "
                    f"FROM devices WHERE UPPER(TRIM(imei)) = UPPER(TRIM(%s)){active_sql} LIMIT 1",
                    (clean_imei,)
                )
                row = cur.fetchone()
                if row:
                    return _serialize_device_row(row)
            return None
    except Exception:
        return None
    finally:
        release_connection(conn)


def get_device_for_branch(branch, include_inactive=False):
    """Return the active registered device for a given branch."""
    br = str(branch or "").strip()
    if not br:
        return None
    conn = get_connection(safe=True)
    if not conn:
        return None
    try:
        active_sql = "" if include_inactive else " AND is_active = 1"
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at "
                f"FROM devices WHERE LOWER(TRIM(branch)) = LOWER(TRIM(%s)){active_sql} "
                f"ORDER BY updated_at DESC, device_id ASC LIMIT 1",
                (br,)
            )
            row = cur.fetchone()
            return _serialize_device_row(row) if row else None
    except Exception:
        return None
    finally:
        release_connection(conn)


def get_device_branch(device_id, imei=None):
    """Return the trusted registered branch for an active scanner device_id (or IMEI), or None."""
    row = resolve_device_identity(device_id=device_id, imei=imei, include_inactive=False)
    if not row:
        return None
    clean_imei = normalize_imei(imei)
    reg_imei = normalize_imei(row.get("imei"))
    if clean_imei and reg_imei and clean_imei.upper() != reg_imei.upper():
        return None
    return row.get("branch") or None


def register_or_update_device(
    device_id,
    branch,
    imei=None,
    device_name=None,
    updated_by="",
    is_active=1,
    require_imei=False,
    create_only=False,
):
    """
    Create or update a registered scanner device with unique IMEI enforcement.
    Raises ValueError on validation failure or duplicate device_id / IMEI conflict.
    """
    dev = str(device_id or "").strip()
    br = str(branch or "").strip()
    if not dev:
        raise ValueError("device_id is required.")
    if not br:
        raise ValueError("A valid branch is required.")

    clean_imei = None
    if imei is not None:
        raw_s = str(imei).strip()
        if raw_s:
            clean_imei, imei_err = validate_imei(raw_s)
            if imei_err:
                raise ValueError(imei_err)
        elif require_imei:
            raise ValueError("IMEI number is required.")
    elif require_imei:
        raise ValueError("IMEI number is required.")

    clean_name = str(device_name).strip() if device_name is not None else None
    active_val = 1 if int(is_active if is_active is not None else 1) else 0

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT device_id, imei, device_name, branch FROM devices WHERE LOWER(TRIM(device_id)) = LOWER(TRIM(%s)) LIMIT 1",
                (dev,)
            )
            existing = cur.fetchone()
            if create_only and existing:
                raise ValueError(f"Device ID '{existing['device_id']}' is already registered.")

            canonical_dev_id = existing["device_id"] if existing else dev

            if clean_imei:
                cur.execute(
                    "SELECT device_id, branch FROM devices "
                    "WHERE UPPER(TRIM(imei)) = UPPER(TRIM(%s)) AND LOWER(TRIM(device_id)) <> LOWER(TRIM(%s)) LIMIT 1",
                    (clean_imei, canonical_dev_id)
                )
                dup = cur.fetchone()
                if dup:
                    raise ValueError(
                        f"IMEI '{clean_imei}' is already registered to device '{dup['device_id']}' ({dup['branch']})."
                    )

            final_imei = clean_imei if imei is not None else (existing.get("imei") if existing else None)
            if final_imei is not None and not str(final_imei).strip():
                final_imei = None
            final_name = clean_name if clean_name is not None else (existing.get("device_name", "") if existing else "")

            cur.execute("""
                INSERT INTO devices (device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT (device_id) DO UPDATE SET
                    imei = EXCLUDED.imei,
                    device_name = EXCLUDED.device_name,
                    branch = EXCLUDED.branch,
                    is_active = EXCLUDED.is_active,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at
            """, (canonical_dev_id, final_imei, final_name, br, active_val, str(updated_by or "")))
            saved = cur.fetchone()
            return _serialize_device_row(saved)
    finally:
        release_connection(conn)


def set_device_branch(device_id, branch, updated_by="", imei=None, device_name=None):
    """Register or update a trusted scanner device_id -> branch mapping (preserves existing IMEI if omitted)."""
    dev = str(device_id or "").strip()
    br = str(branch or "").strip()
    if not dev or not br:
        return False
    register_or_update_device(
        device_id=dev,
        branch=br,
        imei=imei,
        device_name=device_name,
        updated_by=updated_by,
        is_active=1,
        require_imei=False,
        create_only=False,
    )
    return True


def list_devices(branch=None, search=None, include_inactive=True):
    """Return registered scanner devices and summary counts."""
    conn = get_connection(safe=True)
    if not conn:
        return {"devices": [], "stats": {"total": 0, "active": 0, "inactive": 0, "branches": 0}}
    try:
        where = []
        params = []
        if branch and str(branch).strip():
            where.append("LOWER(TRIM(branch)) = LOWER(TRIM(%s))")
            params.append(str(branch).strip())
        if not include_inactive:
            where.append("is_active = 1")
        if search and str(search).strip():
            pat = f"%{str(search).strip()}%"
            where.append("(device_id ILIKE %s OR COALESCE(imei, '') ILIKE %s OR COALESCE(device_name, '') ILIKE %s OR branch ILIKE %s)")
            params.extend([pat, pat, pat, pat])

        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at "
                f"FROM devices{where_sql} ORDER BY updated_at DESC, device_id ASC",
                params
            )
            rows = [_serialize_device_row(r) for r in cur.fetchall()]
        active_cnt = sum(1 for r in rows if r["is_active"] == 1)
        branches_cnt = len({r["branch"].lower() for r in rows if r["branch"]})
        return {
            "devices": rows,
            "stats": {
                "total": len(rows),
                "active": active_cnt,
                "inactive": len(rows) - active_cnt,
                "branches": branches_cnt,
            }
        }
    except Exception:
        return {"devices": [], "stats": {"total": 0, "active": 0, "inactive": 0, "branches": 0}}
    finally:
        release_connection(conn)


def set_device_status(device_id, is_active, updated_by=""):
    """Enable or disable a registered device."""
    dev = str(device_id or "").strip()
    if not dev:
        return None
    active_val = 1 if int(is_active) else 0
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE devices SET is_active = %s, updated_by = %s, updated_at = CURRENT_TIMESTAMP "
                "WHERE LOWER(TRIM(device_id)) = LOWER(TRIM(%s)) "
                "RETURNING device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at",
                (active_val, str(updated_by or ""), dev)
            )
            row = cur.fetchone()
            return _serialize_device_row(row)
    finally:
        release_connection(conn)


def delete_device(device_id):
    """Delete a registered device by device_id."""
    dev = str(device_id or "").strip()
    if not dev:
        return None
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM devices WHERE LOWER(TRIM(device_id)) = LOWER(TRIM(%s)) "
                "RETURNING device_id, imei, device_name, branch, is_active, updated_by, updated_at, created_at",
                (dev,)
            )
            row = cur.fetchone()
            return _serialize_device_row(row)
    finally:
        release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# 8. AUDIT LOGS COLLECTION & SAFE LOGGER
# ─────────────────────────────────────────────────────────────────────────────

class PGAuditLogsCollection:
    def insert_one(self, doc):
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                details_val = doc.get("details")
                if not isinstance(details_val, str):
                    details_val = json.dumps(details_val or {}, default=str)
                cur.execute("""
                    INSERT INTO audit_logs (
                        event_type, category, action, status,
                        actor_username, actor_role, emp_id, emp_name,
                        branch, device_id, ip_address, endpoint,
                        http_method, message, details
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    RETURNING id, created_at
                """, (
                    str(doc.get("event_type") or "SYSTEM")[:80],
                    str(doc.get("category") or "SYSTEM")[:50],
                    str(doc.get("action") or "EVENT")[:120],
                    str(doc.get("status") or "SUCCESS")[:30],
                    str(doc.get("actor_username") or "")[:150],
                    str(doc.get("actor_role") or "")[:50],
                    str(doc.get("emp_id") or "")[:60],
                    str(doc.get("emp_name") or "")[:255],
                    str(doc.get("branch") or "")[:255],
                    str(doc.get("device_id") or "")[:100],
                    str(doc.get("ip_address") or "")[:64],
                    str(doc.get("endpoint") or "")[:160],
                    str(doc.get("http_method") or "")[:16],
                    str(doc.get("message") or ""),
                    details_val,
                ))
                return cur.fetchone()
        except Exception as e:
            print(f"[AuditLog] Insert error: {e}")
            return None
        finally:
            release_connection(conn)

    def query(self, filters=None, limit=100, offset=0):
        conn = get_connection(safe=True)
        if not conn:
            return {"rows": [], "total": 0, "stats": {"total": 0, "success": 0, "rejected": 0, "failed": 0, "warning": 0}}
        filters = filters or {}
        where_clauses = []
        params = []

        if filters.get("category"):
            where_clauses.append("UPPER(category) = UPPER(%s)")
            params.append(str(filters["category"]).strip())
        if filters.get("status"):
            where_clauses.append("UPPER(status) = UPPER(%s)")
            params.append(str(filters["status"]).strip())
        if filters.get("event_type"):
            where_clauses.append("UPPER(event_type) = UPPER(%s)")
            params.append(str(filters["event_type"]).strip())
        if filters.get("emp_id"):
            where_clauses.append("emp_id = %s")
            params.append(str(filters["emp_id"]).strip())
        if filters.get("device_id"):
            where_clauses.append("LOWER(TRIM(device_id)) = LOWER(TRIM(%s))")
            params.append(str(filters["device_id"]).strip())
        if filters.get("branch"):
            where_clauses.append("LOWER(TRIM(branch)) = LOWER(TRIM(%s))")
            params.append(str(filters["branch"]).strip())
        if filters.get("start_date"):
            where_clauses.append("created_at >= %s::timestamp")
            params.append(f"{str(filters['start_date']).strip()} 00:00:00")
        if filters.get("end_date"):
            where_clauses.append("created_at <= %s::timestamp")
            params.append(f"{str(filters['end_date']).strip()} 23:59:59")
        if filters.get("search"):
            q = f"%{str(filters['search']).strip()}%"
            where_clauses.append(
                "(emp_name ILIKE %s OR emp_id ILIKE %s OR actor_username ILIKE %s OR action ILIKE %s OR message ILIKE %s OR branch ILIKE %s OR device_id ILIKE %s OR ip_address ILIKE %s)"
            )
            params.extend([q] * 8)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        lim = max(1, min(500, int(limit or 100)))
        off = max(0, int(offset or 0))

        try:
            with conn.cursor() as cur:
                cur.execute(f"""
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN UPPER(status) = 'SUCCESS' THEN 1 ELSE 0 END) AS success_cnt,
                        SUM(CASE WHEN UPPER(status) = 'REJECTED' THEN 1 ELSE 0 END) AS rejected_cnt,
                        SUM(CASE WHEN UPPER(status) = 'FAILED' THEN 1 ELSE 0 END) AS failed_cnt,
                        SUM(CASE WHEN UPPER(status) = 'WARNING' THEN 1 ELSE 0 END) AS warning_cnt
                    FROM audit_logs {where_sql}
                """, params)
                st = cur.fetchone() or {}
                cur.execute(
                    f"SELECT * FROM audit_logs {where_sql} ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
                    params + [lim, off]
                )
                rows = []
                for r in cur.fetchall() or []:
                    d = dict(r)
                    if hasattr(d.get("created_at"), "strftime"):
                        d["created_at"] = d["created_at"].strftime("%Y-%m-%d %H:%M:%S")
                    if isinstance(d.get("details"), str):
                        try:
                            d["details"] = json.loads(d["details"])
                        except Exception:
                            d["details"] = {}
                    rows.append(d)
                return {
                    "rows": rows,
                    "total": int(st.get("total") or 0),
                    "stats": {
                        "total": int(st.get("total") or 0),
                        "success": int(st.get("success_cnt") or 0),
                        "rejected": int(st.get("rejected_cnt") or 0),
                        "failed": int(st.get("failed_cnt") or 0),
                        "warning": int(st.get("warning_cnt") or 0),
                    }
                }
        except Exception as e:
            print(f"[AuditLog] Query error: {e}")
            return {"rows": [], "total": 0, "stats": {"total": 0, "success": 0, "rejected": 0, "failed": 0, "warning": 0}}
        finally:
            release_connection(conn)


def log_audit_event(
    event_type,
    action,
    status="SUCCESS",
    category="SYSTEM",
    actor_username="",
    actor_role="",
    emp_id="",
    emp_name="",
    branch="",
    device_id="",
    ip_address="",
    endpoint="",
    http_method="",
    message="",
    details=None
):
    """Fail-safe helper to persist an audit log entry to PostgreSQL audit_logs."""
    try:
        col = PGAuditLogsCollection()
        return col.insert_one({
            "event_type": event_type,
            "category": category,
            "action": action,
            "status": status,
            "actor_username": actor_username,
            "actor_role": actor_role,
            "emp_id": emp_id,
            "emp_name": emp_name,
            "branch": branch,
            "device_id": device_id,
            "ip_address": ip_address,
            "endpoint": endpoint,
            "http_method": http_method,
            "message": message,
            "details": details or {},
        })
    except Exception as e:
        print(f"[AuditLog] Helper error: {e}")
        return None

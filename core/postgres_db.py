import os
import json
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

# Connection credentials from environment or defaults
DATABASE_URL = os.getenv("DATABASE_URL")
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", 5432))
PG_USER = os.getenv("PG_USER", "postgres")
PG_PASSWORD = os.getenv("PG_PASSWORD", "postgres")
PG_DATABASE = os.getenv("PG_DATABASE", "smart_attendance")

pg_pool = None
_last_pg_attempt = 0
_pg_attempt_failed = False

def init_pg_pool():
    global pg_pool, _last_pg_attempt, _pg_attempt_failed
    if pg_pool is not None:
        return pg_pool
    import time
    now = time.time()
    if _pg_attempt_failed and (now - _last_pg_attempt) < 60:
        return None
    _last_pg_attempt = now
    try:
        if DATABASE_URL:
            pg_pool = pool.SimpleConnectionPool(1, 20, dsn=DATABASE_URL)
        else:
            pg_pool = pool.SimpleConnectionPool(
                1, 20,
                host=PG_HOST,
                port=PG_PORT,
                user=PG_USER,
                password=PG_PASSWORD,
                dbname=PG_DATABASE,
                connect_timeout=2
            )
        print("[OK] PostgreSQL Connection Pool Initialized.")
        create_tables_if_not_exist()
        _pg_attempt_failed = False
        return pg_pool
    except Exception as e:
        _pg_attempt_failed = True
        print(f"[INFO] PostgreSQL Offline (using local SQLite fallback): {e}")
        return None

def is_pg_ready():
    return pg_pool is not None

def get_connection(safe=False):
    global pg_pool
    if pg_pool is None:
        init_pg_pool()
    if pg_pool is None:
        if safe:
            return None
        raise ConnectionError("PostgreSQL connection pool is not available.")
    try:
        return pg_pool.getconn()
    except Exception:
        if safe:
            return None
        raise

def release_connection(conn):
    if pg_pool and conn:
        pg_pool.putconn(conn)

def create_tables_if_not_exist():
    """Initializes all 6 tables with proper schemas and indexes in PostgreSQL."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # 1. Employees (formerly registered_faces)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id SERIAL PRIMARY KEY,
                name VARCHAR(255) NOT NULL UNIQUE,
                avg_embedding BYTEA,
                registration_date VARCHAR(50),
                group_name VARCHAR(100) DEFAULT 'Default',
                school_college VARCHAR(255) DEFAULT '',
                ecn_code VARCHAR(50) DEFAULT '',
                is_active INT DEFAULT 1,
                leave_date VARCHAR(50)
            );
            CREATE INDEX IF NOT EXISTS idx_emp_group ON employees(group_name);
            CREATE INDEX IF NOT EXISTS idx_emp_school ON employees(school_college);
            CREATE INDEX IF NOT EXISTS idx_emp_active ON employees(is_active);
            CREATE INDEX IF NOT EXISTS idx_emp_ecn ON employees(ecn_code);
            ALTER TABLE employees ADD COLUMN IF NOT EXISTS emp_id INT;
            ALTER TABLE employees ADD COLUMN IF NOT EXISTS device_id VARCHAR(100) DEFAULT 'DEVICE-01';
            ALTER TABLE employees ADD COLUMN IF NOT EXISTS branch VARCHAR(255) DEFAULT '';
            CREATE INDEX IF NOT EXISTS idx_emp_pocket_id ON employees(emp_id);
            """)

            # 2. Groups (shift rules, starting ECN)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS groups (
                id SERIAL PRIMARY KEY,
                group_name VARCHAR(100) NOT NULL,
                shift_in VARCHAR(20) DEFAULT '09:00',
                shift_out VARCHAR(20) DEFAULT '18:00',
                lunch_in VARCHAR(20) DEFAULT '13:00',
                lunch_out VARCHAR(20) DEFAULT '13:45',
                expected_hours VARCHAR(20) DEFAULT '8',
                ecn_code VARCHAR(50) DEFAULT '',
                school_college VARCHAR(255) DEFAULT '',
                CONSTRAINT groups_group_name_school_key UNIQUE (group_name, school_college)
            );
            """)

            # 3. Daily Attendance (using JSONB for high-performance punch logs)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                date VARCHAR(50) PRIMARY KEY,
                attendance JSONB NOT NULL DEFAULT '{}'::jsonb
            );
            """)

            # 4. Users (Authentication for SuperAdmin, Admin, HR)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                name VARCHAR(255),
                role VARCHAR(50) DEFAULT 'admin',
                school_college VARCHAR(255) DEFAULT '',
                email VARCHAR(255) DEFAULT '',
                status VARCHAR(20) DEFAULT 'active',
                api_key VARCHAR(255) DEFAULT '',
                api_key_created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                allowed_apis TEXT DEFAULT '*',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(255) DEFAULT '';
            ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key VARCHAR(255) DEFAULT '';
            ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key_created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;
            ALTER TABLE users ADD COLUMN IF NOT EXISTS allowed_apis TEXT DEFAULT '*';
            CREATE INDEX IF NOT EXISTS idx_users_api_key ON users(api_key);
            """)

            # 5. Email Report Recipients
            cur.execute("""
            CREATE TABLE IF NOT EXISTS recipients (
                id SERIAL PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                name VARCHAR(255) DEFAULT ''
            );
            """)

            # 6. Organization Holidays
            cur.execute("""
            CREATE TABLE IF NOT EXISTS holidays (
                date VARCHAR(50) PRIMARY KEY,
                name VARCHAR(255) DEFAULT ''
            );
            """)

            # Ensure 'Default' group exists for primary default company
            cur.execute("""
            INSERT INTO groups (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, school_college)
            VALUES ('Default', '09:00', '18:00', '13:00', '13:45', '8', 'megascale')
            ON CONFLICT (group_name, school_college) DO NOTHING;
            """)

            # Ensure default superadmin account exists
            from werkzeug.security import generate_password_hash
            default_super_hash = generate_password_hash("superadmin123")
            cur.execute("""
            INSERT INTO users (username, password_hash, name, role, school_college, email, status)
            VALUES ('superadmin', %s, 'Super Administrator', 'superadmin', 'All Organizations', 'superadmin@vibeid.local', 'active')
            ON CONFLICT (username) DO NOTHING;
            """, (default_super_hash,))

            # Backfill unique company API keys for any users that have empty api_key
            import secrets, re
            cur.execute("SELECT id, username, school_college FROM users WHERE api_key IS NULL OR api_key = ''")
            users_without_key = cur.fetchall()
            for u_id, u_name, u_school in users_without_key:
                clean_sc = re.sub(r'[^a-zA-Z0-9]', '', (u_school or u_name).lower()) or 'corp'
                new_key = f"msk_live_{clean_sc}_{secrets.token_hex(16)}"
                cur.execute("UPDATE users SET api_key = %s WHERE id = %s", (new_key, u_id))

            conn.commit()
            print("[OK] PostgreSQL Tables Verified and Ready.")
    finally:
        release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# POSTGRESQL DATA ACCESS & DICTIONARY UPDATE ADAPTER LAYER
# ─────────────────────────────────────────────────────────────────────────────

def split_mongo_path(path: str) -> list:
    """
    Splits a MongoDB-style dot-notated path into components.
    Correctly preserves employee names that contain dots (e.g. 'Dr. Ashish Desai', 'Prof. K. Sharma')
    under the 'attendance' root key.
    """
    if path.startswith("attendance."):
        rest = path[len("attendance."):]
        known_leaf_fields = {
            "name", "IN", "OUT", "LUNCH_IN", "LUNCH_OUT", "history",
            "total_work", "total_work_live", "status_type", "missing_info",
            "shift_total", "time_short", "group_rules", "shift_in", "source",
            "ecn_code", "group_name", "school_college", "present", "half_day",
            "is_leave", "leave_type", "leave_reason", "calculated", "reason", "date"
        }
        for field in known_leaf_fields:
            if rest.endswith("." + field):
                emp_name = rest[:-(len(field) + 1)]
                return ["attendance", emp_name, field]
        return ["attendance", rest]
    return path.split(".")


def apply_json_dict_update(doc: dict, update_spec: dict) -> dict:
    """Recursively applies $set, $push, and $unset operations on a python JSON dict."""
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
    """List subclass that supports PyMongo .sort(...) method chaining."""
    def sort(self, key_or_list, direction=1):
        if isinstance(key_or_list, list):
            for field, order in reversed(key_or_list):
                rev = (order == -1)
                super().sort(key=lambda x: (x.get(field) is None, x.get(field)), reverse=rev)
        elif isinstance(key_or_list, str):
            rev = (direction == -1)
            super().sort(key=lambda x: (x.get(key_or_list) is None, x.get(key_or_list)), reverse=rev)
        return self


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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT date, attendance FROM attendance WHERE date = %s", (str(date_val),))
                row = cur.fetchone()
                if not row:
                    return None
                att = row["attendance"] if isinstance(row["attendance"], dict) else {}
                return {"date": row["date"], "attendance": att}
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
                    # Check for attendance.<name> exists query
                    emp_key = None
                    for k in filter_spec:
                        if k.startswith("attendance.") and filter_spec[k].get("$exists"):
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
                    att = r["attendance"] if isinstance(r["attendance"], dict) else {}
                    results.append({"_id": r["date"], "date": r["date"], "attendance": att})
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
                conn.commit()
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT attendance FROM attendance WHERE date = %s", (str(date_val),))
                row = cur.fetchone()
                if row:
                    curr_att = row["attendance"] if isinstance(row["attendance"], dict) else {}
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
                conn.commit()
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
                conn.commit()
        finally:
            release_connection(conn)


class PGGroupsCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        group_name = filter_spec.get("group_name")
        if not group_name:
            return None
        sc = filter_spec.get("school_college")
        conn = get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                if sc and str(sc).strip():
                    cur.execute("SELECT * FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(group_name), str(sc).strip()))
                    row = cur.fetchone()
                    if row:
                        d = dict(row)
                        d["_id"] = d.get("id")
                        return d
                cur.execute("SELECT * FROM groups WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) ORDER BY id ASC", (str(group_name),))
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
                    doc.get("lunch_out", "13:45"),
                    str(doc.get("expected_hours", "08:15:00")),
                    doc.get("ecn_code", ""),
                    (doc.get("school_college") or "").strip()
                ))
                conn.commit()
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
                    str(data.get("expected_hours", "08:15:00")) if "expected_hours" in data else None,
                    data.get("ecn_code"),
                    sc
                ))
                conn.commit()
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
                conn.commit()
        finally:
            release_connection(conn)


class PGEmployeesCollection:
    def count_documents(self, filter_spec=None):
        conn = get_connection(safe=True)
        if not conn:
            return 0
        try:
            with conn.cursor() as cur:
                if not filter_spec:
                    cur.execute("SELECT COUNT(*) FROM employees")
                elif "is_active" in filter_spec:
                    cur.execute("SELECT COUNT(*) FROM employees WHERE is_active = %s", (int(filter_spec["is_active"]),))
                else:
                    cur.execute("SELECT COUNT(*) FROM employees")
                return cur.fetchone()[0]
        finally:
            release_connection(conn)

    def find_one(self, filter_spec=None, projection=None):
        if not filter_spec:
            return None
        conn = get_connection(safe=True)
        if not conn:
            return None
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                if "name" in filter_spec:
                    name_val = filter_spec["name"]
                    cur.execute("SELECT * FROM employees WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))", (str(name_val),))
                elif "ecn_code" in filter_spec:
                    ecn_val = filter_spec["ecn_code"]
                    cur.execute("SELECT * FROM employees WHERE UPPER(TRIM(ecn_code)) = UPPER(TRIM(%s))", (str(ecn_val),))
                elif "_id" in filter_spec:
                    cur.execute("SELECT * FROM employees WHERE id = %s", (int(filter_spec["_id"]),))
                elif "id" in filter_spec:
                    cur.execute("SELECT * FROM employees WHERE id = %s", (int(filter_spec["id"]),))
                else:
                    return None
                row = cur.fetchone()
                if not row:
                    return None
                d = dict(row)
                d["_id"] = d.get("id")
                d["emp_id"] = d.get("emp_id") or d.get("id")
                return d
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                sql = "SELECT * FROM employees WHERE 1=1"
                params = []
                if filter_spec:
                    if "group_name" in filter_spec:
                        sql += " AND LOWER(TRIM(group_name)) = LOWER(TRIM(%s))"
                        params.append(str(filter_spec["group_name"]))
                    if "school_college" in filter_spec:
                        sc = filter_spec["school_college"]
                        if isinstance(sc, dict) and "$ne" in sc:
                            sql += " AND school_college IS NOT NULL AND school_college != ''"
                        else:
                            val_to_match = sc.pattern.lstrip('^').rstrip('$') if hasattr(sc, 'pattern') else str(sc)
                            sql += " AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))"
                            params.append(str(val_to_match))
                    if "is_active" in filter_spec:
                        sql += " AND is_active = %s"
                        params.append(int(filter_spec["is_active"]))
                    if "ecn_code" in filter_spec:
                        if isinstance(filter_spec["ecn_code"], dict) and filter_spec["ecn_code"].get("$ne") == "":
                            sql += " AND ecn_code IS NOT NULL AND ecn_code != ''"
                        else:
                            sql += " AND UPPER(TRIM(ecn_code)) = UPPER(TRIM(%s))"
                            params.append(str(filter_spec["ecn_code"]))

                sql += " ORDER BY id ASC"
                cur.execute(sql, params)
                rows = cur.fetchall()


                
                results = []
                for r in rows:
                    d = dict(r)
                    d["_id"] = d.get("id")
                    d["emp_id"] = d.get("id")
                    results.append(d)
                return PGCursor(results)
        finally:
            release_connection(conn)

    def distinct(self, field):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if field == "school_college":
                    cur.execute("SELECT DISTINCT school_college FROM employees WHERE school_college IS NOT NULL AND school_college != ''")
                    return [r[0] for r in cur.fetchall()]
                return []
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO employees (name, avg_embedding, registration_date, group_name, school_college, ecn_code, is_active, leave_date)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (name) DO UPDATE SET
                        group_name = EXCLUDED.group_name,
                        school_college = EXCLUDED.school_college,
                        ecn_code = EXCLUDED.ecn_code,
                        is_active = EXCLUDED.is_active,
                        leave_date = EXCLUDED.leave_date
                """, (
                    doc.get("name"),
                    doc.get("avg_embedding"),
                    doc.get("registration_date"),
                    doc.get("group_name", "Default"),
                    doc.get("school_college", ""),
                    doc.get("ecn_code", ""),
                    doc.get("is_active", 1),
                    doc.get("leave_date")
                ))
                conn.commit()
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
                        params.append(psycopg2.Binary(b_val) if isinstance(b_val, (bytes, bytearray)) else b_val)
                
                if not set_clauses:
                    return

                if "name" in filter_spec:
                    where_clause = "LOWER(TRIM(name)) = LOWER(TRIM(%s))"
                    params.append(str(filter_spec["name"]))
                elif "_id" in filter_spec:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["_id"]))
                elif "id" in filter_spec:
                    where_clause = "id = %s"
                    params.append(int(filter_spec["id"]))
                else:
                    return

                sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_clause}"
                cur.execute(sql, params)
                if cur.rowcount == 0 and upsert:
                    name_val = filter_spec.get("name") or data.get("name")
                    raw_emb = data.get("avg_embedding")
                    b_emb = bytes(raw_emb) if (hasattr(raw_emb, '__bytes__') or type(raw_emb).__name__ == 'Binary') else raw_emb
                    cur.execute("""
                        INSERT INTO employees (name, avg_embedding, registration_date, group_name, school_college, ecn_code, is_active, leave_date, emp_id, device_id, branch)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (name) DO UPDATE SET
                            avg_embedding = COALESCE(EXCLUDED.avg_embedding, employees.avg_embedding),
                            group_name = EXCLUDED.group_name,
                            school_college = EXCLUDED.school_college,
                            ecn_code = EXCLUDED.ecn_code,
                            is_active = EXCLUDED.is_active,
                            leave_date = EXCLUDED.leave_date,
                            emp_id = COALESCE(EXCLUDED.emp_id, employees.emp_id),
                            device_id = COALESCE(EXCLUDED.device_id, employees.device_id),
                            branch = COALESCE(EXCLUDED.branch, employees.branch)
                    """, (
                        name_val,
                        psycopg2.Binary(b_emb) if isinstance(b_emb, (bytes, bytearray)) else b_emb,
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
                conn.commit()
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
                
                where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"
                sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_sql}"
                cur.execute(sql, params)
                conn.commit()
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "name" in filter_spec:
                    cur.execute("DELETE FROM employees WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))", (str(filter_spec["name"]),))
                elif "_id" in filter_spec or "id" in filter_spec:
                    emp_id = filter_spec.get("_id") or filter_spec.get("id")
                    cur.execute("DELETE FROM employees WHERE id = %s", (int(emp_id),))
                conn.commit()
        finally:
            release_connection(conn)


class PGUsersCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        conn = get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                sql = "SELECT * FROM users WHERE 1=1"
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

                created_at = doc.get("created_at")
                allowed_apis = doc.get("allowed_apis", "*")
                if isinstance(allowed_apis, (list, tuple)):
                    allowed_apis = ','.join(allowed_apis)
                elif not allowed_apis:
                    allowed_apis = '*'

                if not created_at:
                    cur.execute("""
                        INSERT INTO users (username, password_hash, name, role, school_college, email, status, api_key, allowed_apis)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (username) DO UPDATE SET
                            password_hash = EXCLUDED.password_hash,
                            name = EXCLUDED.name,
                            role = EXCLUDED.role,
                            school_college = EXCLUDED.school_college,
                            email = EXCLUDED.email,
                            status = EXCLUDED.status,
                            api_key = COALESCE(NULLIF(EXCLUDED.api_key, ''), users.api_key),
                            allowed_apis = COALESCE(NULLIF(EXCLUDED.allowed_apis, ''), users.allowed_apis)
                    """, (
                        doc.get("username"),
                        doc.get("password_hash"),
                        doc.get("name"),
                        doc.get("role", "admin"),
                        doc.get("school_college", ""),
                        doc.get("email", ""),
                        doc.get("status", "active"),
                        api_key,
                        allowed_apis
                    ))
                else:
                    cur.execute("""
                        INSERT INTO users (username, password_hash, name, role, school_college, email, status, api_key, allowed_apis, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (username) DO UPDATE SET
                            password_hash = EXCLUDED.password_hash,
                            name = EXCLUDED.name,
                            role = EXCLUDED.role,
                            school_college = EXCLUDED.school_college,
                            email = EXCLUDED.email,
                            status = EXCLUDED.status,
                            api_key = COALESCE(NULLIF(EXCLUDED.api_key, ''), users.api_key),
                            allowed_apis = COALESCE(NULLIF(EXCLUDED.allowed_apis, ''), users.allowed_apis)
                    """, (
                        doc.get("username"),
                        doc.get("password_hash"),
                        doc.get("name"),
                        doc.get("role", "admin"),
                        doc.get("school_college", ""),
                        doc.get("email", ""),
                        doc.get("status", "active"),
                        api_key,
                        allowed_apis,
                        created_at
                    ))
                conn.commit()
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
                conn.commit()
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "username" in filter_spec:
                    cur.execute("DELETE FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM(%s))", (str(filter_spec["username"]),))
                conn.commit()
        finally:
            release_connection(conn)


class PGRecipientsCollection:
    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
                conn.commit()
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "email" in filter_spec:
                    cur.execute("DELETE FROM recipients WHERE LOWER(TRIM(email)) = LOWER(TRIM(%s))", (str(filter_spec["email"]),))
                conn.commit()
        finally:
            release_connection(conn)


class PGHolidaysCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        date_val = filter_spec.get("date")
        if not date_val:
            return None
        conn = get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT date, name FROM holidays WHERE date = %s", (str(date_val),))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return PGCursor([])
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
                conn.commit()
        finally:
            release_connection(conn)

    def delete_one(self, filter_spec):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if "date" in filter_spec:
                    cur.execute("DELETE FROM holidays WHERE date = %s", (str(filter_spec["date"]),))
                conn.commit()
        finally:
            release_connection(conn)


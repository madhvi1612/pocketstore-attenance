import os
import json
import queue
import pymysql
from pymysql.cursors import DictCursor
from dotenv import load_dotenv

load_dotenv()

# MariaDB credentials from environment or defaults
DB_HOST = os.getenv("MARIADB_HOST", os.getenv("DB_HOST", "localhost"))
DB_PORT = int(os.getenv("MARIADB_PORT", os.getenv("DB_PORT", 3306)))
DB_USER = os.getenv("MARIADB_USER", os.getenv("DB_USER", "root"))
DB_PASSWORD = os.getenv("MARIADB_PASSWORD", os.getenv("DB_PASSWORD", "root"))
DB_DATABASE = os.getenv("MARIADB_DATABASE", os.getenv("DB_NAME", "smart_attendance"))
DB_POOL_SIZE = max(1, int(os.getenv("MARIADB_POOL_SIZE", 5)))

_mariadb_connected = False
_last_attempt = 0
_attempt_failed = False
_conn_pool = queue.LifoQueue(maxsize=DB_POOL_SIZE)

def _new_raw_connection():
    return pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_DATABASE,
        charset='utf8mb4',
        cursorclass=DictCursor,
        connect_timeout=3,
        autocommit=True
    )

def init_mariadb_pool():
    global _mariadb_connected, _last_attempt, _attempt_failed
    import time
    now = time.time()
    if _attempt_failed and (now - _last_attempt) < 60:
        return None
    _last_attempt = now
    conn = None
    try:
        conn = _new_raw_connection()
        _mariadb_connected = True
        _attempt_failed = False
        print(f"[OK] MariaDB Connection Pool Initialized ({DB_USER}@{DB_HOST}:{DB_PORT}/{DB_DATABASE}, max={DB_POOL_SIZE}).")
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
        _mariadb_connected = False
        print(f"[INFO] MariaDB Offline (using local SQLite fallback): {e}")
        return None

# Alias for backwards compatibility
init_pg_pool = init_mariadb_pool

def is_mariadb_ready():
    return _mariadb_connected

# Alias for backwards compatibility
is_pg_ready = is_mariadb_ready

def get_connection(safe=False):
    # Try reusing an idle pooled connection first
    while True:
        try:
            conn = _conn_pool.get_nowait()
        except queue.Empty:
            break
        try:
            conn.ping(reconnect=True)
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
        raise ConnectionError(f"MariaDB connection error: {e}")

def release_connection(conn):
    if not conn:
        return
    try:
        if not conn.open:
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
            # 1. Employees table (Face embeddings stored as LONGBLOB)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                avg_embedding LONGBLOB,
                registration_date VARCHAR(50),
                group_name VARCHAR(100) DEFAULT 'Default',
                school_college VARCHAR(255) DEFAULT '',
                ecn_code VARCHAR(50) DEFAULT '',
                is_active INT DEFAULT 1,
                leave_date VARCHAR(50),
                emp_id INT,
                device_id VARCHAR(100) DEFAULT 'DEVICE-01',
                branch VARCHAR(255) DEFAULT '',
                INDEX idx_emp_name (name),
                INDEX idx_emp_group (group_name),
                INDEX idx_emp_school (school_college),
                INDEX idx_emp_active (is_active),
                INDEX idx_emp_ecn (ecn_code),
                INDEX idx_emp_pocket_id (emp_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 2. Groups table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS `groups` (
                id INT AUTO_INCREMENT PRIMARY KEY,
                group_name VARCHAR(100) NOT NULL,
                shift_in VARCHAR(20) DEFAULT '09:00',
                shift_out VARCHAR(20) DEFAULT '18:00',
                lunch_in VARCHAR(20) DEFAULT '13:00',
                lunch_out VARCHAR(20) DEFAULT '14:00',
                expected_hours VARCHAR(20) DEFAULT '8',
                ecn_code VARCHAR(50) DEFAULT '',
                school_college VARCHAR(255) DEFAULT '',
                UNIQUE KEY uq_group_school (group_name, school_college)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 3. Attendance table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                date VARCHAR(50) PRIMARY KEY,
                attendance JSON NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 4. Users table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                name VARCHAR(255),
                role VARCHAR(50) DEFAULT 'admin',
                school_college VARCHAR(255) DEFAULT '',
                email VARCHAR(255) DEFAULT '',
                status VARCHAR(20) DEFAULT 'active',
                api_key VARCHAR(255) DEFAULT '',
                api_key_created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                allowed_apis TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_users_api_key (api_key)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 5. Recipients table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS recipients (
                id INT AUTO_INCREMENT PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                name VARCHAR(255) DEFAULT ''
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 6. Holidays table
            cur.execute("""
            CREATE TABLE IF NOT EXISTS holidays (
                date VARCHAR(50) PRIMARY KEY,
                name VARCHAR(255) DEFAULT ''
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # 7. Trusted Scanner Device-to-Branch Registry
            cur.execute("""
            CREATE TABLE IF NOT EXISTS devices (
                device_id VARCHAR(100) PRIMARY KEY,
                branch VARCHAR(255) NOT NULL,
                is_active INT DEFAULT 1,
                updated_by VARCHAR(255) DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)

            # Default Group
            cur.execute("""
            INSERT IGNORE INTO `groups` (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, school_college)
            VALUES ('Default', '09:00', '18:00', '13:00', '14:00', '8', 'megascale')
            """)

            # Default Superadmin
            from werkzeug.security import generate_password_hash
            default_super_hash = generate_password_hash("superadmin123")
            cur.execute("""
            INSERT IGNORE INTO users (username, password_hash, name, role, school_college, email, status)
            VALUES ('superadmin', %s, 'Super Administrator', 'superadmin', 'All Organizations', 'superadmin@vibeid.local', 'active')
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

            print("[OK] MariaDB Tables Verified and Ready.")
    except Exception as e:
        print(f"[WARN] MariaDB table init warning: {e}")
    finally:
        if close_after:
            release_connection(conn)


# ─────────────────────────────────────────────────────────────────────────────
# DATA ACCESS & MONGODB EMULATION HELPER LAYER
# ─────────────────────────────────────────────────────────────────────────────

def split_mongo_path(path: str) -> list:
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


class MariaDBCursor(list):
    """List subclass supporting PyMongo .sort(...) method chaining."""
    def sort(self, key_or_list, direction=1):
        if isinstance(key_or_list, list):
            for field, order in reversed(key_or_list):
                rev = (order == -1)
                super().sort(key=lambda x: (x.get(field) is None, x.get(field)), reverse=rev)
        elif isinstance(key_or_list, str):
            rev = (direction == -1)
            super().sort(key=lambda x: (x.get(key_or_list) is None, x.get(key_or_list)), reverse=rev)
        return self

PGCursor = MariaDBCursor


# ─────────────────────────────────────────────────────────────────────────────
# 1. ATTENDANCE COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBAttendanceCollection:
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
                    except:
                        att = {}
                return {"date": row["date"], "attendance": att or {}}
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return MariaDBCursor([])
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
                        if k.startswith("attendance.") and filter_spec[k].get("$exists"):
                            emp_key = k[len("attendance."):]
                            break
                    if emp_key:
                        cur.execute("SELECT date, attendance FROM attendance WHERE JSON_CONTAINS_PATH(attendance, 'one', CONCAT('$.\"', %s, '\"')) ORDER BY date ASC", (emp_key,))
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
                        except:
                            att = {}
                    results.append({"_id": r["date"], "date": r["date"], "attendance": att or {}})
                return MariaDBCursor(results)
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        date_val = doc.get("date")
        attendance = doc.get("attendance", {})
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO attendance (date, attendance) VALUES (%s, %s)
                    ON DUPLICATE KEY UPDATE attendance = VALUES(attendance)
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
                    INSERT INTO attendance (date, attendance) VALUES (%s, %s)
                    ON DUPLICATE KEY UPDATE attendance = VALUES(attendance)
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

PGAttendanceCollection = MariaDBAttendanceCollection


# ─────────────────────────────────────────────────────────────────────────────
# 2. GROUPS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBGroupsCollection:
    def find_one(self, filter_spec=None):
        if not filter_spec:
            return None
        group_name = filter_spec.get("group_name")
        if not group_name:
            return None
        sc = filter_spec.get("school_college")
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if sc and str(sc).strip():
                    cur.execute("SELECT * FROM `groups` WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(group_name), str(sc).strip()))
                    row = cur.fetchone()
                    if row:
                        d = dict(row)
                        d["_id"] = d.get("id")
                        return d
                cur.execute("SELECT * FROM `groups` WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) ORDER BY id ASC LIMIT 1", (str(group_name),))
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
            return MariaDBCursor([])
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
                    cur.execute("SELECT * FROM `groups` WHERE LOWER(TRIM(school_college)) = LOWER(TRIM(%s)) ORDER BY id ASC", (sc.strip(),))
                else:
                    cur.execute("SELECT * FROM `groups` ORDER BY id ASC")
                rows = cur.fetchall()
                results = []
                for r in rows:
                    d = dict(r)
                    d["_id"] = d.get("id")
                    results.append(d)
                return MariaDBCursor(results)
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO `groups` (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, ecn_code, school_college)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        shift_in = VALUES(shift_in),
                        shift_out = VALUES(shift_out),
                        lunch_in = VALUES(lunch_in),
                        lunch_out = VALUES(lunch_out),
                        expected_hours = VALUES(expected_hours),
                        ecn_code = VALUES(ecn_code)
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
                    INSERT INTO `groups` (group_name, shift_in, shift_out, lunch_in, lunch_out, expected_hours, ecn_code, school_college)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        shift_in = COALESCE(VALUES(shift_in), `groups`.shift_in),
                        shift_out = COALESCE(VALUES(shift_out), `groups`.shift_out),
                        lunch_in = COALESCE(VALUES(lunch_in), `groups`.lunch_in),
                        lunch_out = COALESCE(VALUES(lunch_out), `groups`.lunch_out),
                        expected_hours = COALESCE(VALUES(expected_hours), `groups`.expected_hours),
                        ecn_code = COALESCE(VALUES(ecn_code), `groups`.ecn_code)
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
                    cur.execute("DELETE FROM `groups` WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s)) AND LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(group_name), str(sc).strip()))
                elif group_name:
                    cur.execute("DELETE FROM `groups` WHERE LOWER(TRIM(group_name)) = LOWER(TRIM(%s))", (str(group_name),))
                elif sc:
                    cur.execute("DELETE FROM `groups` WHERE LOWER(TRIM(school_college)) = LOWER(TRIM(%s))", (str(sc).strip(),))
        finally:
            release_connection(conn)

PGGroupsCollection = MariaDBGroupsCollection


# ─────────────────────────────────────────────────────────────────────────────
# 3. EMPLOYEES COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBEmployeesCollection:
    def count_documents(self, filter_spec=None):
        conn = get_connection(safe=True)
        if not conn:
            return 0
        try:
            with conn.cursor() as cur:
                if not filter_spec:
                    cur.execute("SELECT COUNT(*) as cnt FROM employees")
                elif "is_active" in filter_spec:
                    cur.execute("SELECT COUNT(*) as cnt FROM employees WHERE is_active = %s", (int(filter_spec["is_active"]),))
                else:
                    cur.execute("SELECT COUNT(*) as cnt FROM employees")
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
                if "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                    cur.execute("SELECT * FROM employees WHERE emp_id = %s LIMIT 1", (int(filter_spec["emp_id"]),))
                elif "ecn_code" in filter_spec and filter_spec["ecn_code"]:
                    cur.execute("SELECT * FROM employees WHERE ecn_code = %s LIMIT 1", (str(filter_spec["ecn_code"]),))
                elif "name" in filter_spec:
                    name_val = filter_spec["name"]
                    cur.execute("SELECT * FROM employees WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s)) LIMIT 1", (str(name_val),))
                elif "ecn_code" in filter_spec:
                    ecn_val = filter_spec["ecn_code"]
                    cur.execute("SELECT * FROM employees WHERE UPPER(TRIM(ecn_code)) = UPPER(TRIM(%s)) LIMIT 1", (str(ecn_val),))
                elif "_id" in filter_spec:
                    cur.execute("SELECT * FROM employees WHERE id = %s LIMIT 1", (int(filter_spec["_id"]),))
                elif "id" in filter_spec:
                    cur.execute("SELECT * FROM employees WHERE id = %s LIMIT 1", (int(filter_spec["id"]),))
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

    def find_all_by_emp_id(self, emp_id):
        """Return up to 2 employee records matching exact emp_id for strict uniqueness verification."""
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
                cur.execute("SELECT * FROM employees WHERE emp_id = %s LIMIT 2", (int(emp_str),))
                rows = cur.fetchall() or []
                res = []
                for row in rows:
                    d = dict(row)
                    d["_id"] = d.get("id")
                    res.append(d)
                return res
        finally:
            release_connection(conn)

    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return MariaDBCursor([])
        try:
            with conn.cursor() as cur:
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
                return MariaDBCursor(results)
        finally:
            release_connection(conn)

    def distinct(self, field):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                if field == "school_college":
                    cur.execute("SELECT DISTINCT school_college FROM employees WHERE school_college IS NOT NULL AND school_college != ''")
                    rows = cur.fetchall()
                    return [r["school_college"] for r in rows if r.get("school_college")]
                return []
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                raw_emb = doc.get("avg_embedding")
                b_emb = bytes(raw_emb) if (hasattr(raw_emb, '__bytes__') or type(raw_emb).__name__ == 'Binary') else raw_emb
                cur.execute("""
                    INSERT INTO employees (name, avg_embedding, registration_date, group_name, school_college, ecn_code, is_active, leave_date)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        group_name = VALUES(group_name),
                        school_college = VALUES(school_college),
                        ecn_code = VALUES(ecn_code),
                        is_active = VALUES(is_active),
                        leave_date = VALUES(leave_date)
                """, (
                    doc.get("name"),
                    b_emb,
                    doc.get("registration_date"),
                    doc.get("group_name", "Default"),
                    doc.get("school_college", ""),
                    doc.get("ecn_code", ""),
                    doc.get("is_active", 1),
                    doc.get("leave_date")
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
                    if k in ["name", "group_name", "school_college", "ecn_code", "is_active", "leave_date", "registration_date", "emp_id", "device_id", "branch"]:
                        set_clauses.append(f"{k} = %s")
                        params.append(v)
                    elif k == "avg_embedding":
                        set_clauses.append("avg_embedding = %s")
                        b_val = bytes(v) if (hasattr(v, '__bytes__') or type(v).__name__ == 'Binary') else v
                        params.append(b_val)
                
                if not set_clauses:
                    return

                if "emp_id" in filter_spec and filter_spec["emp_id"] is not None:
                    where_clause = "emp_id = %s"
                    params.append(int(filter_spec["emp_id"]))
                elif "ecn_code" in filter_spec and filter_spec["ecn_code"]:
                    where_clause = "ecn_code = %s"
                    params.append(str(filter_spec["ecn_code"]))
                elif "name" in filter_spec:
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

                where_param = params[-1]
                cur.execute(f"SELECT id FROM employees WHERE {where_clause} LIMIT 1", (where_param,))
                exists_row = cur.fetchone()
                if exists_row:
                    sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_clause}"
                    cur.execute(sql, params)
                elif upsert:
                    name_val = filter_spec.get("name") or data.get("name")
                    raw_emb = data.get("avg_embedding")
                    b_emb = bytes(raw_emb) if (hasattr(raw_emb, '__bytes__') or type(raw_emb).__name__ == 'Binary') else raw_emb
                    cur.execute("""
                        INSERT INTO employees (name, avg_embedding, registration_date, group_name, school_college, ecn_code, is_active, leave_date, emp_id, device_id, branch)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON DUPLICATE KEY UPDATE
                            avg_embedding = COALESCE(VALUES(avg_embedding), employees.avg_embedding),
                            group_name = VALUES(group_name),
                            school_college = VALUES(school_college),
                            ecn_code = VALUES(ecn_code),
                            is_active = VALUES(is_active),
                            leave_date = VALUES(leave_date),
                            emp_id = COALESCE(VALUES(emp_id), employees.emp_id),
                            device_id = COALESCE(VALUES(device_id), employees.device_id),
                            branch = COALESCE(VALUES(branch), employees.branch)
                    """, (
                        name_val,
                        b_emb,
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
                
                where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"
                sql = f"UPDATE employees SET {', '.join(set_clauses)} WHERE {where_sql}"
                cur.execute(sql, params)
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
        finally:
            release_connection(conn)

PGEmployeesCollection = MariaDBEmployeesCollection


# ─────────────────────────────────────────────────────────────────────────────
# 4. USERS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBUsersCollection:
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
            return MariaDBCursor([])
        try:
            with conn.cursor() as cur:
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
                return MariaDBCursor(results)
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
                    ON DUPLICATE KEY UPDATE
                        password_hash = VALUES(password_hash),
                        name = VALUES(name),
                        role = VALUES(role),
                        school_college = VALUES(school_college),
                        email = VALUES(email),
                        status = VALUES(status),
                        api_key = COALESCE(NULLIF(VALUES(api_key), ''), users.api_key),
                        allowed_apis = COALESCE(NULLIF(VALUES(allowed_apis), ''), users.allowed_apis)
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

PGUsersCollection = MariaDBUsersCollection


# ─────────────────────────────────────────────────────────────────────────────
# 5. RECIPIENTS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBRecipientsCollection:
    def find(self, filter_spec=None, projection=None):
        conn = get_connection(safe=True)
        if not conn:
            return MariaDBCursor([])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT email, name FROM recipients ORDER BY id ASC")
                rows = cur.fetchall()
                return MariaDBCursor([dict(r) for r in rows])
        finally:
            release_connection(conn)

    def insert_one(self, doc):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT IGNORE INTO recipients (email, name) VALUES (%s, %s)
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

PGRecipientsCollection = MariaDBRecipientsCollection


# ─────────────────────────────────────────────────────────────────────────────
# 6. HOLIDAYS COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

class MariaDBHolidaysCollection:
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
            return MariaDBCursor([])
        try:
            with conn.cursor() as cur:
                if filter_spec and "date" in filter_spec and isinstance(filter_spec["date"], dict):
                    cond = filter_spec["date"]
                    cur.execute("SELECT date, name FROM holidays WHERE date >= %s AND date <= %s ORDER BY date ASC", (str(cond.get("$gte")), str(cond.get("$lte"))))
                else:
                    cur.execute("SELECT date, name FROM holidays ORDER BY date ASC")
                rows = cur.fetchall()
                return MariaDBCursor([dict(r) for r in rows])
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
                    ON DUPLICATE KEY UPDATE name = VALUES(name)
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

PGHolidaysCollection = MariaDBHolidaysCollection


# ─────────────────────────────────────────────────────────────────────────────
# 7. TRUSTED DEVICE-TO-BRANCH REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

def get_device_branch(device_id):
    """Return the trusted registered branch for an active scanner device_id, or None."""
    dev = str(device_id or "").strip()
    if not dev:
        return None
    conn = get_connection(safe=True)
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT branch FROM devices WHERE LOWER(TRIM(device_id)) = LOWER(TRIM(%s)) AND is_active = 1 LIMIT 1",
                (dev,)
            )
            row = cur.fetchone()
            if row and row.get("branch"):
                return str(row["branch"]).strip()
            return None
    except Exception:
        return None
    finally:
        release_connection(conn)


def set_device_branch(device_id, branch, updated_by=""):
    """Register or update a trusted scanner device_id -> branch mapping."""
    dev = str(device_id or "").strip()
    br = str(branch or "").strip()
    if not dev or not br:
        return False
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO devices (device_id, branch, is_active, updated_by)
                VALUES (%s, %s, 1, %s)
                ON DUPLICATE KEY UPDATE
                    branch = VALUES(branch),
                    is_active = 1,
                    updated_by = VALUES(updated_by)
            """, (dev, br, str(updated_by or "")))
        return True
    finally:
        release_connection(conn)

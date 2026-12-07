"""
PocketStore Attendance Integration Service.
Pushes biometric punch events to PocketStore via:
  POST /api/biometrics/device/punch   <- primary (all attendance)
  GET  /api/staff                     <- staff list
  POST /api/auth/login                <- admin / manager login

NOTE: Old /api/attendance endpoint is NO LONGER USED.
"""

import os
import json
import threading
import requests
from datetime import datetime
from core.config import DATA_DIR
from dotenv import load_dotenv
from urllib.parse import urlparse

load_dotenv()

_http_local = threading.local()

def _get_http_session():
    """Return a thread-local requests.Session for safe HTTP connection reuse."""
    sess = getattr(_http_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _http_local.session = sess
    return sess

def get_pocketstore_base_url():
    """Retrieve base PocketStore URL from .env or derive from specific endpoints."""
    base = os.getenv("POCKETSTORE_BASE_URL", "").strip().rstrip("/")
    if base:
        return base
    for env_k in ["POCKETSTORE_PUNCH_URL", "POCKETSTORE_STAFF_URL", "POCKETSTORE_LOGIN_URL", "POCKETSTORE_API_URL"]:
        val = os.getenv(env_k, "").strip()
        if val and "://" in val:
            p = urlparse(val)
            return f"{p.scheme}://{p.netloc}"
    return "http://localhost:3000"

def get_pocketstore_api_key():
    """Retrieve PocketStore API key from environment."""
    return os.getenv("POCKETSTORE_API_KEY", "").strip()

def get_pocketstore_device_id():
    """Retrieve default PocketStore device ID from environment."""
    return os.getenv("POCKETSTORE_DEVICE_ID", "").strip()

def get_pocketstore_login_url():
    """Retrieve PocketStore login API URL from environment or base URL."""
    url = os.getenv("POCKETSTORE_LOGIN_URL", "").strip()
    return url if url else f"{get_pocketstore_base_url()}/api/auth/login"

def get_pocketstore_punch_url():
    """Retrieve PocketStore biometrics device punch URL from environment or base URL."""
    url = os.getenv("POCKETSTORE_PUNCH_URL", "").strip()
    return url if url else f"{get_pocketstore_base_url()}/api/biometrics/device/punch"

def get_pocketstore_staff_url():
    """Retrieve PocketStore staff URL from environment or base URL."""
    url = os.getenv("POCKETSTORE_STAFF_URL", "").strip()
    return url if url else f"{get_pocketstore_base_url()}/api/staff"

def get_pocketstore_attendance_url():
    """Retrieve PocketStore attendance API URL from environment or base URL."""
    url = os.getenv("POCKETSTORE_API_URL", "").strip()
    return url if url else f"{get_pocketstore_base_url()}/api/attendance"

# Dynamic fallback aliases
DEFAULT_API_URL = get_pocketstore_attendance_url()
DEFAULT_STAFF_URL = get_pocketstore_staff_url()
DEFAULT_LOGIN_URL = get_pocketstore_login_url()
DEFAULT_PUNCH_URL = get_pocketstore_punch_url()
DEFAULT_API_KEY = get_pocketstore_api_key()
DEFAULT_DEVICE_ID = get_pocketstore_device_id()

def pocketstore_admin_login(email, password, role="admin"):
    """
    Authenticate user with PocketStore login API.
    Data: {"email": "...", "password": "..."}
    Note: Do not send 'role' in payload.
    """
    login_url = get_pocketstore_login_url()
    clean_email = (email or "").strip()
    clean_password = (password or "").strip()

    if not clean_email or not clean_password:
        return {"success": False, "message": "Email and password are required"}

    # Strict payload: ONLY email and password
    payload = {
        "email": clean_email,
        "password": clean_password
    }

    try:
        print(f"[{datetime.now()}] [PocketStore] Authenticating user ({clean_email}) with {login_url}")
        api_key = get_pocketstore_api_key()
        resp = _get_http_session().post(
            login_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "X-API-KEY": api_key,
                "X-API-Key": api_key
            },
            timeout=10
        )
        print(f"[{datetime.now()}] [PocketStore] Response HTTP {resp.status_code}: {resp.text}")
        
        try:
            res_data = resp.json()
        except Exception as json_err:
            res_data = None
            print(f"[{datetime.now()}] [PocketStore] Failed to parse JSON response: {json_err}")

        if res_data:
            status = str(res_data.get("status", "")).lower()
            success_flag = res_data.get("success")
            
            # Successful if status is "success" or success is True or user object exists and HTTP is 200
            if status == "success" or success_flag is True or (resp.status_code == 200 and ("user" in res_data or "data" in res_data)):
                user_obj = res_data.get("user") or res_data.get("data")
                if not isinstance(user_obj, dict):
                    user_obj = res_data

                user_name = (
                    user_obj.get("name") or 
                    res_data.get("name") or 
                    user_obj.get("username") or 
                    clean_email.split("@")[0]
                )
                
                # Check raw role returned from pocketstore api (admin, manager, etc.)
                raw_role = (
                    user_obj.get("role") or 
                    res_data.get("role") or 
                    user_obj.get("roll") or 
                    role or 
                    "admin"
                ).strip().lower()

                # Raw branch returned from pocketstore api (e.g. branch_number, branch, branch_name)
                raw_branch = (
                    user_obj.get("branch_number") or 
                    res_data.get("branch_number") or 
                    user_obj.get("branch") or 
                    res_data.get("branch") or 
                    user_obj.get("branch_name") or 
                    ""
                )
                
                # Map role & branch isolation:
                # If role is 'admin', user can access all branches
                # If role is 'manager', user is scoped strictly to their assigned branch
                if "admin" in raw_role:
                    app_role = "superadmin"
                    branch_scope = "All Organizations"
                else:
                    app_role = "admin"
                    # Format branch, e.g. "1" -> "Branch 1", or keep "Branch 1"
                    if raw_branch:
                        branch_str = str(raw_branch).strip()
                        if branch_str.isdigit():
                            branch_scope = f"Branch {branch_str}"
                        elif not branch_str.lower().startswith("branch"):
                            branch_scope = f"Branch {branch_str}"
                        else:
                            branch_scope = branch_str.title()
                    else:
                        branch_scope = "Branch 1"

                token = (
                    res_data.get("token") or 
                    user_obj.get("token") or 
                    res_data.get("session_id") or 
                    res_data.get("access_token") or 
                    ""
                )
                
                return {
                    "success": True,
                    "message": res_data.get("message", "Login successful"),
                    "user": {
                        "username": clean_email,
                        "name": user_name,
                        "role": app_role,
                        "pocketstore_role": raw_role,
                        "school_college": branch_scope,
                        "branch": branch_scope,
                        "email": clean_email,
                        "status": "active",
                        "token": token
                    },
                    "raw": res_data
                }
            else:
                msg = res_data.get("message") or res_data.get("error") or "Invalid email or password"
                return {
                    "success": False,
                    "message": msg,
                    "raw": res_data
                }
        else:
            if resp.status_code == 200:
                return {
                    "success": True,
                    "user": {
                        "username": clean_email,
                        "name": clean_email.split("@")[0],
                        "role": "admin",
                        "school_college": "PocketStore",
                        "branch": "Branch 1",
                        "status": "active"
                    }
                }
            return {
                "success": False,
                "message": f"PocketStore server error (HTTP {resp.status_code})"
            }
    except Exception as e:
        err_str = str(e)
        print(f"[{datetime.now()}] [PocketStore] Admin login exception: {err_str}")
        return {
            "success": False,
            "message": f"Cannot connect to PocketStore server: {err_str}"
        }

def get_pocketstore_config():
    """Retrieve PocketStore configuration from environment variables."""
    api_url = get_pocketstore_attendance_url()
    staff_url = get_pocketstore_staff_url()
    api_key = get_pocketstore_api_key()
    device_id = get_pocketstore_device_id()
    return api_url, staff_url, api_key, device_id

def fetch_pocketstore_staff(device_id=None, branch=None):
    """
    Fetch staff list from PocketStore API.
    GET /api/staff or /api/staff?branch=<branch>
    Header: X-API-KEY: <key>
    """
    api_url, staff_url, api_key, default_device = get_pocketstore_config()
    target_url = staff_url
    
    params = {}
    if branch is not None and str(branch).strip():
        # User can pass branch=1, branch="branch 1", etc.
        b_val = str(branch).strip()
        # If user passed "branch 1" or "Branch 1", extract number or pass as-is
        b_clean = b_val.lower().replace("branch", "").strip()
        params["branch"] = b_clean if b_clean else b_val
    elif device_id:
        dev = str(device_id).strip()
        # If device_id contains branch number like DEVICE-01 -> 1
        if dev.startswith("DEVICE-") and dev.replace("DEVICE-", "").isdigit():
            params["branch"] = str(int(dev.replace("DEVICE-", "")))

    headers = {
        "X-API-KEY": api_key,
        "X-API-Key": api_key
    }

    try:
        print(f"[{datetime.now()}] [PocketStore] API CALL -> GET {target_url} | params={params}", flush=True)
        resp = _get_http_session().get(target_url, headers=headers, params=params, timeout=15)
        print(f"[{datetime.now()}] [PocketStore] API RESPONSE <- GET {target_url} | HTTP {resp.status_code} | body={resp.text[:500]}", flush=True)
        if resp.status_code == 200:
            data = resp.json()
            raw_staff = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])

            # Normalize staff items to make sure emp_id is present
            normalized_staff = []
            for s in raw_staff:
                if not isinstance(s, dict):
                    continue
                # If deleted, skip
                if s.get("is_delete") == 1:
                    continue
                emp_id = s.get("staff_id") or s.get("id") or s.get("emp_id")
                item = dict(s)
                item["emp_id"] = emp_id
                item["id"] = emp_id
                item["staff_id"] = emp_id
                normalized_staff.append(item)

            resp_branch = str(params.get("branch") or "")

            # ── Client-side branch filtering ─────────────────────────────────
            # Enforce strict branch isolation so a manager NEVER sees another branch's staff.
            if resp_branch:
                b_num = resp_branch.lower().replace("branch", "").strip()
                filtered = []
                for s in normalized_staff:
                    # PocketStore returns "branch" field like "branch 1", "Branch 1" etc.
                    s_branch_raw = str(s.get("branch") or "").strip().lower().replace("branch", "").strip()
                    if s_branch_raw == b_num:
                        filtered.append(s)
                # STRICT: always use filtered list, even if empty — never leak other branch staff
                normalized_staff = filtered
                if filtered:
                    print(f"[{datetime.now()}] [PocketStore] After branch filter ({resp_branch}): {len(normalized_staff)} staff")
                else:
                    print(f"[{datetime.now()}] [PocketStore] Branch filter '{resp_branch}' found 0 matches — PocketStore may already filter server-side or no staff in this branch")

            print(f"[{datetime.now()}] [PocketStore] Final staff count: {len(normalized_staff)} (Branch: {resp_branch or 'ALL'})")
            return {
                "success": True,
                "count": len(normalized_staff),
                "branch": resp_branch,
                "staff": normalized_staff
            }
        else:
            print(f"[{datetime.now()}] [PocketStore] Failed to fetch staff (HTTP {resp.status_code}): {resp.text}")
            return {
                "success": False,
                "message": f"PocketStore returned HTTP {resp.status_code}: {resp.text}",
                "staff": []
            }
    except Exception as e:
        err_str = str(e)
        print(f"[{datetime.now()}] [PocketStore] Error fetching staff: {err_str}")
        return {
            "success": False,
            "message": f"Cannot connect to PocketStore server ({target_url}): {err_str}",
            "staff": []
        }

def load_manual_emp_map():
    """
    Load optional manual mapping from data/pocketstore_emp_map.json.
    Format: {"employee_name": emp_id_number}
    """
    map_file = os.path.join(DATA_DIR, "pocketstore_emp_map.json")
    if os.path.exists(map_file):
        try:
            with open(map_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {k.strip().lower(): int(v) for k, v in data.items()}
        except Exception as e:
            print(f"[{datetime.now()}] [PocketStore] Error loading pocketstore_emp_map.json: {e}")
    return {}

def resolve_emp_id(name):
    """
    Resolves the PocketStore emp_id for a given employee name:
    1. Checks local SQLite database (registered_faces).
    2. Checks PocketStore staff API directly.
    """
    info = resolve_emp_info(name)
    return info.get("emp_id") if info else None

_STAFF_CACHE = {"timestamp": 0, "staff": [], "device_id": None, "branch": ""}

def get_cached_pocketstore_staff(device_id=None, force=False):
    """Retrieve staff list from PocketStore API with in-memory caching."""
    import time
    global _STAFF_CACHE
    now = time.time()
    dev = (device_id or get_pocketstore_device_id()).strip()
    if not force and _STAFF_CACHE["staff"] and _STAFF_CACHE["device_id"] == dev and (now - _STAFF_CACHE["timestamp"]) < 180:
        return _STAFF_CACHE["staff"], _STAFF_CACHE.get("branch", "")
    
    res = fetch_pocketstore_staff(dev)
    if res.get("success") and res.get("staff"):
        _STAFF_CACHE = {
            "timestamp": now,
            "staff": res["staff"],
            "device_id": dev,
            "branch": res.get("branch", "")
        }
        return res["staff"], res.get("branch", "")
    return _STAFF_CACHE.get("staff", []), _STAFF_CACHE.get("branch", "")

def resolve_emp_info(name, device_id=None, emp_id=None):
    """
    Resolves employee info (emp_id, device_id, branch) using:
    1. PostgreSQL employees table (by emp_id strictly when emp_id is provided)
    2. PocketStore staff API (name fallback only for legacy callers without emp_id).
    Never guesses identity using name matching when emp_id is given.
    """
    has_emp_id = emp_id is not None and str(emp_id).strip() != ""
    emp_id_str = str(emp_id).strip() if has_emp_id else ""
    if not has_emp_id and not name:
        return None

    clean_name = (name or "").strip()
    clean_lower = clean_name.lower()
    dev = (device_id or DEFAULT_DEVICE_ID).strip()

    # 1. Check PostgreSQL employees table
    try:
        from core.database import registered_faces_col
        if registered_faces_col is not None:
            doc = None
            if has_emp_id:
                if emp_id_str.isdigit():
                    doc = registered_faces_col.find_one({"emp_id": int(emp_id_str)})
            elif clean_name:
                doc = registered_faces_col.find_one({"name": clean_name})
            if doc and doc.get("emp_id") is not None:
                found_id = doc["emp_id"]
                return {
                    "emp_id": int(found_id) if str(found_id).isdigit() else str(found_id),
                    "device_id": dev or doc.get("device_id") or "",
                    "branch": doc.get("branch") or doc.get("school_college") or ""
                }
    except Exception as pg_err:
        print(f"[{datetime.now()}] [PocketStore] PostgreSQL lookup error: {pg_err}")

    # If emp_id was explicitly provided but not found in PostgreSQL, never guess by name
    if has_emp_id:
        return None

    # 2. Check PocketStore Staff List directly from get_staff.php API
    try:
        staff_list, branch = get_cached_pocketstore_staff(dev)
        if staff_list:
            for s in staff_list:
                s_name = (s.get("name") or "").strip().lower()
                # Exact or containment match
                if s_name == clean_lower or clean_lower in s_name or s_name in clean_lower:
                    emp_id = int(s["emp_id"])
                    s_branch = s.get("branch") or branch or ""

                    print(f"[{datetime.now()}] [PocketStore] Matched '{clean_name}' with get_staff.php -> emp_id={emp_id}, branch={s_branch}")
                    return {
                        "emp_id": emp_id,
                        "device_id": dev,
                        "branch": s_branch
                    }
    except Exception as api_err:
        print(f"[{datetime.now()}] [PocketStore] get_staff API lookup error: {api_err}")

    # 3. Check manual mapping
    manual_map = load_manual_emp_map()
    if clean_lower in manual_map:
        return {"emp_id": manual_map[clean_lower], "device_id": dev, "branch": ""}

    return None

def _branch_num(branch_raw):
    """
    Extract numeric branch string from any format:
    'branch 2' -> '2', 'Branch 2' -> '2', '2' -> '2', 'branch1' -> '1'
    """
    if not branch_raw:
        return "1"
    b = str(branch_raw).strip().lower().replace("branch", "").strip()
    return b if b else "1"


def send_pocketstore_device_punch(staff_id, branch, device_id, work_date,
                                   in_time=None, out_time=None,
                                   lunch_in=None, lunch_out=None):
    """
    POST /api/biometrics/device/punch
    Sends the full day's attendance record for one employee.
    Fields: device_id, branch (numeric str), staff_id, work_date,
            in_time, out_time, lunch_in, lunch_out, source
    """
    punch_url = get_pocketstore_punch_url()
    api_key   = os.getenv("POCKETSTORE_API_KEY", DEFAULT_API_KEY).strip()

    branch_str    = _branch_num(branch)
    configured_device_id = os.getenv("POCKETSTORE_DEVICE_ID")
    if device_id is not None and not device_id.strip():
        device_id_str = ""
    elif configured_device_id is not None and not configured_device_id.strip():
        device_id_str = ""
    else:
        device_id_str = (device_id or configured_device_id or DEFAULT_DEVICE_ID).strip()

    staff_id_val = int(staff_id) if str(staff_id).strip().isdigit() else str(staff_id).strip()
    payload = {
        "branch":    branch_str,
        "staff_id":  staff_id_val,
        "work_date": str(work_date),
        "source":    "biometric_scanner"
    }
    if device_id_str:
        payload["device_id"] = device_id_str
    # Only include punch fields that have an actual value
    if in_time:    payload["in_time"]    = str(in_time)
    if out_time:   payload["out_time"]   = str(out_time)
    if lunch_in:   payload["lunch_in"]   = str(lunch_in)
    if lunch_out:  payload["lunch_out"]  = str(lunch_out)

    headers = {
        "Content-Type": "application/json",
        "X-API-KEY":    api_key,
        "X-API-Key":    api_key
    }

    try:
        print(f"[{datetime.now()}] [PocketStore] API CALL -> POST {punch_url} | payload={json.dumps(payload)}", flush=True)
        resp = _get_http_session().post(punch_url, json=payload, headers=headers, timeout=15)
        print(f"[{datetime.now()}] [PocketStore] API RESPONSE <- POST {punch_url} | HTTP {resp.status_code} | body={resp.text}", flush=True)
        try:
            rjson = resp.json()
        except Exception:
            rjson = resp.text
        if resp.status_code in (200, 201):
            print(f"[{datetime.now()}] [PocketStore] Punch success (HTTP {resp.status_code}): {rjson}", flush=True)
            try:
                from core.database import log_audit_event
                log_audit_event(
                    event_type="POCKETSTORE_SYNC",
                    action=f"Synced punch for staff {staff_id_val}",
                    status="SUCCESS",
                    category="SYNC",
                    emp_id=str(staff_id_val),
                    branch=branch_str,
                    device_id=device_id_str,
                    endpoint=punch_url,
                    http_method="POST",
                    message=f"PocketStore sync HTTP {resp.status_code}",
                    details={"work_date": str(work_date), "in_time": in_time, "out_time": out_time, "lunch_in": lunch_in, "lunch_out": lunch_out}
                )
            except Exception:
                pass
            return True
        else:
            print(f"[{datetime.now()}] [PocketStore] Punch failed (HTTP {resp.status_code}): {rjson}", flush=True)
            try:
                from core.database import log_audit_event
                log_audit_event(
                    event_type="POCKETSTORE_SYNC",
                    action=f"Failed punch sync for staff {staff_id_val}",
                    status="FAILED",
                    category="SYNC",
                    emp_id=str(staff_id_val),
                    branch=branch_str,
                    device_id=device_id_str,
                    endpoint=punch_url,
                    http_method="POST",
                    message=f"PocketStore HTTP {resp.status_code}",
                    details={"work_date": str(work_date), "response": rjson}
                )
            except Exception:
                pass
            return False
    except Exception as e:
        print(f"[{datetime.now()}] [PocketStore] Punch connection error: {e}", flush=True)
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="POCKETSTORE_SYNC",
                action=f"PocketStore sync error for staff {staff_id_val}",
                status="FAILED",
                category="SYNC",
                emp_id=str(staff_id_val),
                branch=branch_str,
                device_id=device_id_str,
                endpoint=punch_url,
                http_method="POST",
                message=str(e),
                details={"work_date": str(work_date)}
            )
        except Exception:
            pass
        return False


def sync_punch_event(name, punch_mode, punch_time, date_str=None, emp_id=None, device_id=None):
    """
    Called on every face-scan punch (IN / OUT / LUNCH_IN / LUNCH_OUT).
    Requires a valid unique emp_id, looks up the employee's full day record
    by emp_id from local DB, and pushes it to PocketStore via /api/biometrics/device/punch.
    """
    try:
        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")

        if emp_id is None or str(emp_id).strip() == "":
            print(f"[{datetime.now()}] [PocketStore] Rejected sync: missing unique emp_id for '{name}'.", flush=True)
            return False

        print(f"[{datetime.now()}] [PocketStore] sync_punch_event started: name='{name}', emp_id={emp_id}, mode={punch_mode}, time={punch_time}, date={date_str}", flush=True)
        info = resolve_emp_info(name, device_id=device_id, emp_id=emp_id)
        if not info or info.get("emp_id") is None:
            print(f"[{datetime.now()}] [PocketStore] Cannot sync: no valid employee record for emp_id={emp_id}.", flush=True)
            return False

        resolved_emp_id = info["emp_id"]
        resolved_device_id = device_id or info.get("device_id") or os.getenv("POCKETSTORE_DEVICE_ID", DEFAULT_DEVICE_ID)
        branch = info.get("branch") or ""

        def _clean_t(v):
            s = str(v or "").strip()
            return s if s and s not in ("-", "--:--", "--:--:--", "None", "null") else None

        # Read today's full record from local DB strictly by emp_id
        in_time = out_time = lunch_in = lunch_out = None
        try:
            from core.database import attendance_col
            day_doc = attendance_col.find_one({"date": date_str})
            if day_doc:
                att_map = day_doc.get("attendance", {}) or {}
                rec = att_map.get(str(resolved_emp_id), {}) or {}
                in_time    = _clean_t(rec.get("IN"))
                out_time   = _clean_t(rec.get("OUT"))
                lunch_in   = _clean_t(rec.get("LUNCH_IN"))
                lunch_out  = _clean_t(rec.get("LUNCH_OUT"))

                # Also check raw history when computed fields aren't populated yet
                if not (in_time or out_time or lunch_in or lunch_out):
                    for h in rec.get("history", []):
                        m = h.get("mode", "")
                        t = h.get("time")
                        if m == "IN"       and not in_time:    in_time    = t
                        elif m == "OUT"    and not out_time:   out_time   = t
                        elif m == "LUNCH_IN"  and not lunch_in:   lunch_in   = t
                        elif m == "LUNCH_OUT" and not lunch_out:  lunch_out  = t
        except Exception as db_err:
            print(f"[{datetime.now()}] [PocketStore] DB read error: {db_err}", flush=True)

        # Override / fill the field matching the current punch event
        mode_upper = str(punch_mode).upper().strip()
        if   mode_upper == "IN":        in_time   = punch_time
        elif mode_upper == "OUT":       out_time  = punch_time
        elif mode_upper == "LUNCH_IN":  lunch_in  = punch_time
        elif mode_upper == "LUNCH_OUT": lunch_out = punch_time

        return send_pocketstore_device_punch(
            staff_id   = resolved_emp_id,
            branch     = branch,
            device_id  = resolved_device_id,
            work_date  = date_str,
            in_time    = in_time,
            out_time   = out_time,
            lunch_in   = lunch_in,
            lunch_out  = lunch_out
        )
    except Exception as sync_err:
        import traceback
        print(f"[{datetime.now()}] [PocketStore] sync_punch_event error: {sync_err}", flush=True)
        traceback.print_exc()
        return False


def sync_pocketstore_day(date_str=None):
    """
    Bulk sync: reads all attendance from local DB for a given date and
    pushes each employee's full record to PocketStore via
    /api/biometrics/device/punch  (new API, no old /api/attendance).
    """
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")

    from core.database import attendance_col
    day_data = attendance_col.find_one({"date": date_str})
    if not day_data or not day_data.get("attendance"):
        print(f"[{datetime.now()}] [PocketStore] No attendance data for {date_str}.")
        return {
            "date": date_str,
            "total": 0,
            "sent": 0,
            "failed": 0,
            "skipped_no_emp_id": 0,
            "skipped_no_punch": 0
        }

    success_count = 0
    fail_count    = 0
    skipped_no_emp_id = 0
    skipped_no_punch = 0
    attendance = day_data["attendance"]

    for name, record in attendance.items():
        info = resolve_emp_info(name)
        if not info or not info.get("emp_id"):
            print(f"[{datetime.now()}] [PocketStore] Skipping '{name}': no emp_id.")
            skipped_no_emp_id += 1
            continue

        emp_id    = info["emp_id"]
        branch    = info.get("branch") or ""

        # Collect punch times from computed fields first, then history
        in_time = record.get("IN") or None
        out_time = record.get("OUT") or None
        lunch_in = record.get("LUNCH_IN") or None
        lunch_out = record.get("LUNCH_OUT") or None

        for h in record.get("history", []):
            m = h.get("mode", "")
            t = h.get("time")
            if m == "IN"        and not in_time:    in_time    = t
            elif m == "OUT"     and not out_time:   out_time   = t
            elif m in ("LUNCH_IN", "BREAK_IN") and not lunch_in:   lunch_in   = t
            elif m in ("LUNCH_OUT", "BREAK_OUT") and not lunch_out:  lunch_out  = t

        if not (in_time or out_time or lunch_in or lunch_out):
            skipped_no_punch += 1
            continue   # nothing to push

        ok = send_pocketstore_device_punch(
            staff_id  = emp_id,
            branch    = branch,
            device_id = "",
            work_date = date_str,
            in_time   = in_time,
            out_time  = out_time,
            lunch_in  = lunch_in,
            lunch_out = lunch_out
        )
        if ok:
            success_count += 1
        else:
            fail_count += 1

    print(f"[{datetime.now()}] [PocketStore] Day sync complete for {date_str}: "
          f"{success_count} success, {fail_count} failed.")
    return {
        "date": date_str,
        "total": len(attendance),
        "sent": success_count,
        "failed": fail_count,
        "skipped_no_emp_id": skipped_no_emp_id,
        "skipped_no_punch": skipped_no_punch
    }

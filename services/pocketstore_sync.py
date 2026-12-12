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

def _is_deleted_flag(val):
    """
    Interpret PocketStore is_delete field (bool, int, or string):
      - is_delete: true  (1 / "true")  -> True  (deleted / inactive -> is_active = 0)
      - is_delete: false (0 / "false") -> False (active -> is_active = 1)
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return int(val) == 1
    return str(val or "").strip().lower() in ("1", "true", "yes", "deleted")


def _extract_external_id(staff_item):
    """Extract external Staff API primary `id` (mapped to employees.ecn_code)."""
    if not isinstance(staff_item, dict):
        return ""
    for key in ("id", "staff_id", "ecn_code"):
        val = staff_item.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return ""


def _extract_emp_id(staff_item):
    """Extract numeric `emp_id` (mapped to employees.emp_id)."""
    if not isinstance(staff_item, dict):
        return None
    for key in ("emp_id", "staff_id", "id"):
        val = staff_item.get(key)
        if val is not None and str(val).strip() != "":
            s = str(val).strip()
            return int(s) if s.lstrip("-").isdigit() else None
    return None


_STAFF_STATUS_CACHE = {"ts": 0.0, "last_attempt_ts": 0.0, "by_ecn": {}, "by_emp_id": {}, "ok": False}


def _update_staff_status_cache(raw_staff):
    """Cache active status (is_active: 1 if is_delete is False, 0 if True) by both ecn_code and emp_id."""
    import time
    by_ecn = {}
    by_emp_id = {}
    if isinstance(raw_staff, list):
        for s in raw_staff:
            if not isinstance(s, dict):
                continue
            is_del = _is_deleted_flag(s.get("is_delete"))
            is_act = not is_del
            ecn = _extract_external_id(s)
            if ecn:
                by_ecn[ecn] = is_act
            eid = _extract_emp_id(s)
            if eid is not None:
                eid_str = str(eid)
                by_emp_id[eid_str] = bool(by_emp_id.get(eid_str, False) or is_act)
    _STAFF_STATUS_CACHE["ts"] = time.time()
    _STAFF_STATUS_CACHE["by_ecn"] = by_ecn
    _STAFF_STATUS_CACHE["by_emp_id"] = by_emp_id
    _STAFF_STATUS_CACHE["ok"] = True
    return by_ecn, by_emp_id


def _run_prisma_staff_sync(raw_staff):
    """Invoke Node Prisma ORM staff sync transaction (`services/prisma_staff_sync.js`)."""
    import subprocess
    backend_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(backend_root, "services", "prisma_staff_sync.js")
    if not os.path.exists(script_path):
        return None
    proc = subprocess.run(
        ["node", script_path],
        input=json.dumps(raw_staff, default=str),
        capture_output=True,
        text=True,
        cwd=backend_root,
        timeout=60,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "Prisma sync failed").strip()
        raise RuntimeError(f"Prisma staff sync failed: {err_msg}")
    out = json.loads((proc.stdout or "{}").strip() or "{}")
    if not out.get("success"):
        raise RuntimeError(out.get("error") or "Prisma staff sync returned unsuccessful status")
    return out


def _sync_staff_via_collection(raw_staff, registered_faces_col):
    """Fallback/in-memory sync using registered_faces_col matching Prisma field mapping."""
    stats = {"total": len(raw_staff), "created": 0, "updated": 0, "deactivated": 0, "reactivated": 0, "skipped": 0}
    records = []

    for s in raw_staff:
        if not isinstance(s, dict):
            stats["skipped"] += 1
            continue
        ecn_code = _extract_external_id(s)
        if not ecn_code:
            stats["skipped"] += 1
            continue

        emp_id = _extract_emp_id(s)
        is_deleted = _is_deleted_flag(s.get("is_delete"))
        is_active = 0 if is_deleted else 1
        emp_name = str(s.get("name") or "").strip() or f"Employee {ecn_code}"
        branch = str(s.get("branch") or "").strip() if s.get("branch") is not None else ""
        joining_date = str(s.get("joining_date")).strip() if s.get("joining_date") not in (None, "") else None
        leaving_date = str(s.get("leaving_date")).strip() if s.get("leaving_date") not in (None, "") else None

        existing = None
        try:
            existing = registered_faces_col.find_one({"ecn_code": ecn_code})
        except Exception:
            existing = None

        if existing:
            prev_val = existing.get("is_active")
            prev_active = 1 if prev_val is None else int(prev_val)
            upd = {
                "ecn_code": ecn_code,
                "emp_id": emp_id if emp_id is not None else existing.get("emp_id"),
                "name": emp_name or existing.get("name", ""),
                "branch": branch or existing.get("branch", ""),
                "school_college": branch or existing.get("school_college", ""),
                "registration_date": joining_date if joining_date is not None else existing.get("registration_date"),
                "leave_date": leaving_date,
                "is_active": is_active,
            }
            flt = {"id": existing["id"]} if existing.get("id") is not None else {"ecn_code": ecn_code}
            registered_faces_col.update_one(flt, {"$set": upd})
            stats["updated"] += 1
            if prev_active != is_active:
                if is_active == 0:
                    stats["deactivated"] += 1
                else:
                    stats["reactivated"] += 1
            merged = dict(existing)
            merged.update(upd)
            records.append(merged)
        else:
            new_doc = {
                "ecn_code": ecn_code,
                "emp_id": emp_id,
                "name": emp_name,
                "branch": branch,
                "school_college": branch,
                "registration_date": joining_date,
                "leave_date": leaving_date,
                "is_active": is_active,
                "avg_embedding": None,
                "group_name": "Default",
                "device_id": "DEVICE-01",
            }
            registered_faces_col.update_one({"ecn_code": ecn_code}, {"$set": new_doc}, upsert=True)
            created_row = registered_faces_col.find_one({"ecn_code": ecn_code}) or new_doc
            stats["created"] += 1
            if is_active == 0:
                stats["deactivated"] += 1
            records.append(created_row)

    return {"success": True, "stats": stats, "records": records}


def sync_pocketstore_staff_to_db(raw_staff, complete=True):
    """
    Synchronize External Staff API records into `employees` using Prisma ORM (`services/prisma_staff_sync.js`)
    inside a single transaction, falling back to collection operations only for mocked unit tests.
      - API `id` -> `ecn_code` (primary matching reference)
      - API `emp_id` -> `emp_id`
      - API `is_delete: false` -> `is_active = 1`
      - API `is_delete: true`  -> `is_active = 0`
      - Preserves `avg_embedding` and never deletes records or assumes missing rows are deleted.
    """
    if not isinstance(raw_staff, list) or not raw_staff:
        return {"created": 0, "updated": 0, "deactivated": 0, "reactivated": 0, "skipped": 0}

    _update_staff_status_cache(raw_staff)

    try:
        from core.database import registered_faces_col, log_audit_event
        from core.postgres_db import PGEmployeesCollection
    except Exception:
        return {"created": 0, "updated": 0, "deactivated": 0, "reactivated": 0, "skipped": 0}

    if registered_faces_col is None:
        return {"created": 0, "updated": 0, "deactivated": 0, "reactivated": 0, "skipped": 0}

    sync_res = None
    is_real_pg = isinstance(registered_faces_col, PGEmployeesCollection)
    if is_real_pg:
        try:
            sync_res = _run_prisma_staff_sync(raw_staff)
        except Exception as prisma_err:
            print(f"[{datetime.now()}] [PocketStore] Prisma sync error, falling back to PG transaction: {prisma_err}", flush=True)

    if sync_res is None:
        sync_res = _sync_staff_via_collection(raw_staff, registered_faces_col)

    stats = sync_res.get("stats", {})
    if stats.get("deactivated", 0) > 0 or stats.get("reactivated", 0) > 0:
        try:
            import core.ai_model as ai
            ai.reload_brain()
        except Exception as ai_err:
            print(f"[{datetime.now()}] [PocketStore] reload_brain after staff sync warning: {ai_err}", flush=True)
        try:
            log_audit_event(
                event_type="STAFF_SYNC",
                action=f"Synchronized {len(raw_staff)} PocketStore staff records",
                status="SUCCESS",
                category="SYNC",
                message=f"created={stats.get('created', 0)}, updated={stats.get('updated', 0)}, deactivated={stats.get('deactivated', 0)}, reactivated={stats.get('reactivated', 0)}",
                details=stats,
            )
        except Exception:
            pass

    return stats


def _fetch_all_staff_pages(branch=None, device_id=None, timeout=10):
    """
    Fetch all staff records from the external Staff API, supporting both non-paginated
    and paginated responses (`page`, `totalPages`/`total_pages`, `next_page`, `has_more`).
    Returns (ok: bool, raw_staff: list, error_message: str | None, base_params: dict).
    """
    _, staff_url, api_key, _ = get_pocketstore_config()
    base_params = {}
    if branch is not None and str(branch).strip():
        b_val = str(branch).strip()
        b_clean = b_val.lower().replace("branch", "").strip()
        base_params["branch"] = b_clean if b_clean else b_val
    elif device_id:
        dev = str(device_id).strip()
        if dev.startswith("DEVICE-") and dev.replace("DEVICE-", "").isdigit():
            base_params["branch"] = str(int(dev.replace("DEVICE-", "")))

    headers = {
        "x-api-key": api_key,
        "X-API-KEY": api_key,
        "X-API-Key": api_key,
    }

    all_items = []
    seen_page_sigs = set()
    page = 1
    max_pages = 50

    try:
        while page <= max_pages:
            req_params = dict(base_params)
            if page > 1:
                req_params["page"] = page

            print(f"[{datetime.now()}] [PocketStore] API CALL -> GET {staff_url} | params={req_params}", flush=True)
            resp = _get_http_session().get(staff_url, headers=headers, params=req_params, timeout=timeout)
            print(f"[{datetime.now()}] [PocketStore] API RESPONSE <- GET {staff_url} | HTTP {resp.status_code} | body={resp.text[:500]}", flush=True)

            if resp.status_code != 200:
                return False, [], f"PocketStore returned HTTP {resp.status_code}: {resp.text}", base_params

            try:
                payload = resp.json()
            except Exception as je:
                return False, [], f"Invalid JSON response from PocketStore Staff API: {je}", base_params

            page_items = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            if not isinstance(page_items, list):
                return False, [], "Unexpected staff payload format from PocketStore API.", base_params

            if not page_items:
                break

            page_sig = tuple(_extract_external_id(x) or str(x.get("emp_id")) for x in page_items[:10] if isinstance(x, dict))
            if page > 1 and page_sig and page_sig in seen_page_sigs:
                break
            if page_sig:
                seen_page_sigs.add(page_sig)

            all_items.extend(page_items)

            # Determine if API actually has further pages
            has_next = False
            if isinstance(payload, dict):
                pag = payload.get("pagination") if isinstance(payload.get("pagination"), dict) else {}
                total_pages = payload.get("total_pages") or payload.get("totalPages") or pag.get("total_pages") or pag.get("totalPages")
                next_page = payload.get("next_page") or payload.get("nextPage") or pag.get("next_page") or pag.get("nextPage") or payload.get("next")
                has_more = payload.get("has_more") if "has_more" in payload else payload.get("hasMore", pag.get("has_more", pag.get("hasMore")))

                if total_pages is not None and str(total_pages).isdigit() and int(total_pages) > page:
                    has_next = True
                elif next_page is not None and str(next_page).strip().lower() not in ("", "none", "null", "false", "0"):
                    has_next = True
                elif isinstance(has_more, bool) and has_more:
                    has_next = True

            if not has_next:
                break
            page += 1

        return True, all_items, None, base_params
    except Exception as e:
        err_str = str(e)
        print(f"[{datetime.now()}] [PocketStore] Error fetching staff: {err_str}", flush=True)
        return False, [], f"Cannot connect to PocketStore server ({staff_url}): {err_str}", base_params


def prepare_staff_for_registration(external_id=None, emp_id=None):
    """
    Real-time Face Registration Integration (Workflow A + B, fail-closed):
      1. Fetch & synchronize latest staff records from the external Staff API (Prisma ORM).
      2. Fail closed (503) if the Staff API is unreachable or returns an invalid response.
      3. Identify employee strictly by external `id` (`ecn_code`).
      4. Block registration if missing or if API `is_delete = true` (`is_active = 0`).
      5. Allow registration if `is_delete = false` (`is_active = 1`) and return DB employee record.
    """
    ext_str = str(external_id or "").strip()
    emp_str = str(emp_id or "").strip()
    if not ext_str:
        ext_str = emp_str

    if not ext_str:
        return {
            "allowed": False,
            "http_status": 400,
            "message": "External employee identifier (ecn_code / API id) is required for face registration.",
            "employee": None,
            "api_synced": False,
        }

    ok, raw_staff, err_msg, _ = _fetch_all_staff_pages(timeout=8)
    if not ok:
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="STAFF_API_UNAVAILABLE",
                action="Blocked registration due to unreachable Staff API",
                status="FAILED",
                category="SYNC",
                emp_id=emp_str,
                message=err_msg or "Staff API unreachable",
                details={"ecn_code": ext_str},
            )
        except Exception:
            pass
        return {
            "allowed": False,
            "http_status": 503,
            "message": "Staff API is unavailable; cannot verify employee status for registration. Please try again later.",
            "employee": None,
            "api_synced": False,
            "api_error": err_msg,
        }

    sync_pocketstore_staff_to_db(raw_staff, complete=True)

    # Check whether external id exists in fetched API response
    matched_api = None
    for s in raw_staff:
        if isinstance(s, dict) and _extract_external_id(s) == ext_str:
            matched_api = s
            break

    if not matched_api:
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="EMPLOYEE_NOT_FOUND_IN_STAFF_API",
                action=f"Blocked registration: ecn_code {ext_str} missing in Staff API",
                status="REJECTED",
                category="SECURITY",
                emp_id=emp_str,
                message=f"Employee ecn_code={ext_str} not found in Staff API.",
                details={"ecn_code": ext_str},
            )
        except Exception:
            pass
        return {
            "allowed": False,
            "http_status": 403,
            "message": f"Employee '{ext_str}' was not found in the external Staff API. Face registration is not allowed.",
            "employee": None,
            "api_synced": True,
        }

    try:
        from core.database import registered_faces_col
    except Exception:
        registered_faces_col = None

    emp_row = None
    if registered_faces_col is not None:
        try:
            emp_row = registered_faces_col.find_one({"ecn_code": ext_str})
        except Exception:
            emp_row = None

    if not emp_row:
        is_act = 0 if _is_deleted_flag(matched_api.get("is_delete")) else 1
        emp_row = {
            "ecn_code": ext_str,
            "emp_id": _extract_emp_id(matched_api),
            "name": str(matched_api.get("name") or "").strip(),
            "branch": str(matched_api.get("branch") or "").strip(),
            "registration_date": matched_api.get("joining_date"),
            "leave_date": matched_api.get("leaving_date"),
            "is_active": is_act,
        }

    raw_act = emp_row.get("is_active")
    is_act = 1 if raw_act is None else int(raw_act)
    if is_act != 1:
        return {
            "allowed": False,
            "http_status": 403,
            "message": "Employee is deleted or inactive. Face recognition is not allowed.",
            "employee": emp_row,
            "api_synced": True,
        }
    return {
        "allowed": True,
        "http_status": 200,
        "message": "Employee is active for face registration.",
        "employee": emp_row,
        "api_synced": True,
    }


def maybe_sync_pocketstore_staff(cache_ttl=60, force=False, timeout=4):
    """
    Sync external Staff API -> DB at most once every `cache_ttl` seconds (unless `force=True`).
    Never deactivates existing records if the external API is unreachable or fails.
    """
    import time
    now = time.time()
    last_try = _STAFF_STATUS_CACHE.get("last_attempt_ts", 0.0)
    if not force and (now - last_try) <= cache_ttl:
        return _STAFF_STATUS_CACHE.get("ok", False)

    _STAFF_STATUS_CACHE["last_attempt_ts"] = now
    ok, raw_staff, _err_msg, _ = _fetch_all_staff_pages(timeout=timeout)
    if ok:
        sync_pocketstore_staff_to_db(raw_staff, complete=True)
        return True
    return False


def verify_employee_realtime_status(ecn_code=None, emp_id=None):
    """
    Real-time fail-closed status check against the Staff API during face scan (Section 4 & 5):
      1. Calls Staff API directly to inspect latest `is_delete` value for `ecn_code` (= API `id`).
      2. If Staff API is unreachable / errors -> fails closed (503) without modifying local DB.
      3. If employee is missing in Staff API -> blocks scan (403) without deleting local DB record and logs event.
      4. If `is_delete = true` -> immediately updates local `is_active = 0` (preserving avg_embedding), reloads AI brain, and blocks scan (403).
      5. If `is_delete = false` -> ensures local `is_active = 1` and allows scan (200).
    """
    ext_str = str(ecn_code or "").strip()
    emp_str = str(emp_id or "").strip()
    if not ext_str:
        return {
            "allowed": False,
            "http_status": 403,
            "code": "MISSING_EXTERNAL_ECN_CODE",
            "message": "Employee external identifier (ecn_code) is missing. Face recognition is not allowed.",
            "employee": None,
        }

    ok, raw_staff, err_msg, _ = _fetch_all_staff_pages(timeout=5)
    if not ok:
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="STAFF_API_UNAVAILABLE",
                action=f"Blocked face scan for ecn_code {ext_str}: Staff API unavailable",
                status="FAILED",
                category="SYNC",
                emp_id=emp_str,
                message=err_msg or "Staff API unreachable",
                details={"ecn_code": ext_str},
            )
        except Exception:
            pass
        return {
            "allowed": False,
            "http_status": 503,
            "code": "STAFF_API_UNAVAILABLE",
            "message": "Cannot verify employee status: external Staff API cannot be reached.",
            "employee": None,
        }

    # Match strictly by API `id` == local `ecn_code`
    matched_api = None
    for s in raw_staff:
        if isinstance(s, dict) and _extract_external_id(s) == ext_str:
            matched_api = s
            break

    if not matched_api:
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="EMPLOYEE_NOT_FOUND_IN_STAFF_API",
                action=f"Face scan blocked: ecn_code {ext_str} missing in Staff API",
                status="REJECTED",
                category="SECURITY",
                emp_id=emp_str,
                message="Employee record not found in external Staff API.",
                details={"ecn_code": ext_str},
            )
        except Exception:
            pass
        return {
            "allowed": False,
            "http_status": 403,
            "code": "EMPLOYEE_NOT_FOUND_IN_API",
            "message": "Employee is deleted or inactive. Face recognition is not allowed.",
            "employee": None,
        }

    # Immediately sync matched employee into local DB via Prisma ORM (updates is_active while preserving avg_embedding)
    sync_pocketstore_staff_to_db([matched_api], complete=False)

    is_deleted = _is_deleted_flag(matched_api.get("is_delete"))
    try:
        from core.database import registered_faces_col
        local_row = registered_faces_col.find_one({"ecn_code": ext_str}) if registered_faces_col is not None else None
    except Exception:
        local_row = None

    if is_deleted:
        try:
            import core.ai_model as ai
            ai.reload_brain()
        except Exception:
            pass
        try:
            from core.database import log_audit_event
            log_audit_event(
                event_type="SOFT_DELETED_FACE_BLOCKED",
                action=f"Blocked face scan for deleted employee ecn_code {ext_str}",
                status="REJECTED",
                category="SECURITY",
                emp_id=emp_str,
                emp_name=str(matched_api.get("name") or ""),
                branch=str(matched_api.get("branch") or ""),
                message="Employee is deleted or inactive. Face recognition is not allowed.",
                details={"ecn_code": ext_str, "is_delete": True, "is_active": 0},
            )
        except Exception:
            pass
        return {
            "allowed": False,
            "http_status": 403,
            "code": "EMPLOYEE_DELETED_OR_INACTIVE",
            "message": "Employee is deleted or inactive. Face recognition is not allowed.",
            "employee": local_row,
        }

    return {
        "allowed": True,
        "http_status": 200,
        "code": "ACTIVE",
        "message": "Employee is active.",
        "employee": local_row,
    }


def verify_pocketstore_emp_active(emp_id=None, external_id=None, cache_ttl=0):
    """Compatibility wrapper returning (allowed: bool, message: str) from real-time Staff API check."""
    res = verify_employee_realtime_status(ecn_code=external_id or emp_id, emp_id=emp_id)
    return bool(res.get("allowed")), str(res.get("message") or "")


def fetch_pocketstore_staff(device_id=None, branch=None, include_deleted=False):
    """
    Fetch staff list from PocketStore API with pagination + Prisma DB synchronization.
    Mapping:
      - API `id` -> `ecn_code`
      - API `emp_id` -> `emp_id`
      - API `is_delete: false` -> `is_active: 1` (active)
      - API `is_delete: true`  -> `is_active: 0` (deleted/inactive)
    """
    ok, raw_staff, err_msg, params = _fetch_all_staff_pages(branch=branch, device_id=device_id, timeout=15)
    if not ok:
        return {
            "success": False,
            "message": err_msg or "Failed to fetch staff from PocketStore API.",
            "staff": []
        }

    # Synchronize all fetched staff records into PostgreSQL via Prisma ORM
    sync_stats = sync_pocketstore_staff_to_db(raw_staff, complete=True)

    # Normalize & deduplicate staff items by external id (`ecn_code`):
    # is_delete=False -> is_active=1 (active), is_delete=True -> is_active=0 (deleted)
    normalized_staff = []
    seen_external_ids = set()
    for s in raw_staff:
        if not isinstance(s, dict):
            continue
        is_deleted = _is_deleted_flag(s.get("is_delete"))
        is_active_int = 0 if is_deleted else 1
        if is_active_int == 0 and not include_deleted:
            continue

        ecn_code = _extract_external_id(s)
        emp_id = _extract_emp_id(s)
        dedup_key = ecn_code or (str(emp_id) if emp_id is not None else "")
        if not dedup_key or dedup_key in seen_external_ids:
            continue
        seen_external_ids.add(dedup_key)

        item = dict(s)
        item["id"] = int(ecn_code) if ecn_code.isdigit() else ecn_code
        item["staff_id"] = item["id"]
        item["ecn_code"] = ecn_code
        item["emp_id"] = emp_id
        item["is_delete"] = bool(is_deleted)
        item["is_active"] = is_active_int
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
        "sync_stats": sync_stats,
        "staff": normalized_staff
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

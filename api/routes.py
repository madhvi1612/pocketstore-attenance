
#uses two databases: SQLite and MongoDB.

# SQlite
# Employee names
# Face embeddings stored as binary data
# Registration dates
# Employee groups and active status

# mongoDB
# Daily attendance and punch history
# Check-in, check-out, and lunch timings
# Employee groups and shift rules
# Holidays and email recipients

import os        #creates directories, reads environment variables, builds paths, and removes files.

# Cap native BLAS/OpenMP/ONNX thread pools before cv2/numpy/ai_model import
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NO_ALBUMENTATIONS_UPDATE"):
    os.environ.setdefault(_env_key, "1")

import secrets  # used to generate secure, random API keys
from concurrent.futures import ThreadPoolExecutor
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.exceptions import HTTPException
from core.database import db  # imports your MongoDB database connection

import cv2       #processes captured face images
import time      #provides timestamps and is used for duplicate-scan prevention
import base64    #decodes images sent by the browser
import pickle    #converts a facial embedding into bytes for database storage
import json      #handles JSON-related operation
import re        #regular expressions for ECN parsing and formatting
import smtplib   #connects to an SMTP server for email
import numpy as np #processes arrays and compares facial embeddings
import threading    #allows multiple tasks to run simultaneously   
from datetime import datetime, timedelta   #provides date and time functionalities 
from flask import Blueprint, render_template_string, request, jsonify, send_from_directory, make_response
# Blueprint groups related Flask routes into one module.
# render_template_string renders the HTML stored directly in a Python string.
# request reads data sent by the browser, including JSON bodies, query parameters, and uploaded files.
# jsonify converts Python dictionaries and lists into JSON HTTP responses.
# send_from_directory serves files from a specified directory, such as a service worker or manifest.

from email.mime.multipart import MIMEMultipart #creates an email containing multiple parts
from email.mime.text import MIMEText           #creates plain-text email body
from email.mime.base import MIMEBase           #represents an attachment, such as a PDF
from email import encoders                     #encodes email content for transmission

from core.config import BASE_DIR, LOG_FILE, AUTO_REPORT_DIR, ATTENDANCE_IMG_ROOT, STATIC_DIR, DATA_DIR  #processes arrays and compares facial embeddings
from core.database import attendance_col, recipients_col, holidays_col, groups_col, registered_faces_col, users_col, db, RECOGNITION_THRESHOLD, is_pg_ready, log_audit_event
from core.postgres_db import get_device_branch, set_device_branch, resolve_device_identity, register_or_update_device, list_devices, normalize_imei
import core.ai_model as ai                      #imports ai_model.py for face-recognition and embedding generation.    
from core.time_utils import to_sec, format_sec, calculate_work_duration, get_enhanced_record       # time-related calculation utilities.
from services.report_service import check_and_send_daily_report   #daily-attendance report generation and email
from services.pocketstore_sync import sync_punch_event, verify_employee_realtime_status, prepare_staff_for_registration, fetch_pocketstore_staff, maybe_sync_pocketstore_staff

bp = Blueprint('api', __name__)      #creates a Flask Blueprint named api that allows you to organize routes separately from your main Flask application.

mobile_dir = STATIC_DIR              #This stores the path to the static files.

# Bounded background worker pool to prevent unbounded OS thread creation under CloudLinux NPROC limits
_bg_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vibeid-bg")
_report_lock = threading.Lock()
_recalc_lock = threading.Lock()


def _audit(
    event_type,
    action,
    status="SUCCESS",
    category="SYSTEM",
    auth=None,
    actor_username="",
    actor_role="",
    emp_id="",
    emp_name="",
    branch="",
    device_id="",
    message="",
    details=None,
):
    """Fail-safe helper to persist an audit movement event into PostgreSQL."""
    try:
        if auth and isinstance(auth, dict):
            actor_username = actor_username or auth.get("username", "")
            actor_role = actor_role or auth.get("role", "")
            branch = branch or auth.get("school_college", "")
        ip_addr = ""
        endpoint = ""
        http_method = ""
        try:
            ip_addr = (request.headers.get("X-Forwarded-For") or request.remote_addr or "").split(",")[0].strip()
            endpoint = request.path or ""
            http_method = request.method or ""
        except Exception:
            pass
        log_audit_event(
            event_type=event_type,
            action=action,
            status=status,
            category=category,
            actor_username=actor_username,
            actor_role=actor_role,
            emp_id=emp_id,
            emp_name=emp_name,
            branch=branch,
            device_id=device_id,
            ip_address=ip_addr,
            endpoint=endpoint,
            http_method=http_method,
            message=message,
            details=details,
        )
    except Exception:
        pass

def _run_daily_report_once():
    """Run daily report check without overlapping concurrent executions."""
    if not _report_lock.acquire(blocking=False):
        return
    try:
        check_and_send_daily_report()
    finally:
        _report_lock.release()

# ECN Sequential Helper Functions
def parse_ecn(ecn_str):
    """
    Parses an ECN string into (prefix, start_number, num_digits).
    Strips hyphens (user requested: should not show - in this).
    E.g.: 'IT101' -> ('IT', 101, 3), 'IT-101' -> ('IT', 101, 3), 'EMP001' -> ('EMP', 1, 3), '101' -> ('', 101, 3), 'IT' -> ('IT', 101, 3)
    """
    if not ecn_str:
        return ("", 0, 0)
    s = str(ecn_str).strip().replace('-', '')
    m = re.match(r'^(.*?)(\d+)$', s)
    if m:
        prefix = m.group(1).upper()
        digits = m.group(2)
        return (prefix, int(digits), len(digits))
    else:
        return (s.upper(), 101, 3)

def format_ecn(prefix, number, num_digits=3):
    if not number or number <= 0:
        return ""
    digits = max(1, num_digits)
    return f"{prefix}{number:0{digits}d}"

def sequence_group_members(group_name, start_ecn_str):
    """
    Sequences all existing members of group_name in MongoDB in ascending order of emp_id.
    E.g. If start_ecn_str = 'IT101', members receive IT101, IT102, IT103...
    """
    if not group_name or group_name == 'Default':
        return
    prefix, start_num, digits_len = parse_ecn(start_ecn_str)
    if not start_num:
        return
    try:
        if registered_faces_col is not None:
            docs = list(registered_faces_col.find({"group_name": group_name}).sort([("emp_id", 1), ("_id", 1)]))
            for idx, doc in enumerate(docs):
                cur_num = start_num + idx
                cur_ecn = format_ecn(prefix, cur_num, digits_len)
                if doc.get("ecn_code") != cur_ecn:
                    registered_faces_col.update_one({"_id": doc["_id"]}, {"$set": {"ecn_code": cur_ecn}})
    except Exception as e:
        print(f"sequence_group_members error for {group_name}:", e)

def get_next_group_ecn(group_name):
    """
    Finds the next sequential ascending ECN code for a new member joining group_name in MongoDB.
    """
    if not group_name or group_name == 'Default':
        return ""
    group_doc = groups_col.find_one({"group_name": group_name}) if groups_col is not None else None
    base_ecn = (group_doc.get("ecn_code", "") if group_doc else "").strip()
    if not base_ecn:
        return ""
    
    prefix, start_num, digits_len = parse_ecn(base_ecn)
    if not start_num:
        return ""

    try:
        max_num = start_num - 1
        if registered_faces_col is not None:
            docs = registered_faces_col.find({"group_name": group_name, "ecn_code": {"$exists": True, "$ne": ""}}, {"ecn_code": 1})
            for doc in docs:
                c_prefix, c_num, _ = parse_ecn(doc.get("ecn_code", ""))
                if c_prefix == prefix and c_num > max_num:
                    max_num = c_num
        
        next_num = max(start_num, max_num + 1)
        return format_ecn(prefix, next_num, digits_len)
    except Exception as e:
        print(f"get_next_group_ecn error for {group_name}:", e)
        return ""

def sync_existing_group_sequences():
    if not is_pg_ready():
        return
    try:
        if groups_col is not None:
            for g in groups_col.find():
                g_name = g.get('group_name')
                base_ecn = (g.get('ecn_code') or '').strip()
                if g_name and g_name != 'Default' and base_ecn:
                    sequence_group_members(g_name, base_ecn)
    except Exception as e:
        print("sync_existing_group_sequences error:", e)

sync_existing_group_sequences()

# ------------------------------------------------------------------------------
# COMPANY-WISE API AUTHENTICATION & ACCESS ISOLATION LAYER
# ------------------------------------------------------------------------------
def generate_company_key(company_name="corp"):
    clean_name = re.sub(r'[^a-zA-Z0-9]', '', (company_name or 'corp').lower()) or 'corp'
    return f"msk_live_{clean_name}_{secrets.token_hex(16)}"

def get_request_auth():
    """
    Validates company authentication from request headers or query params.
    Accepts:
      - Header 'X-API-Key: <key>'
      - Header 'Authorization: Bearer <key>'
      - Header 'X-Company-Key: <key>'
      - Query parameter '?api_key=<key>'
      - Header 'X-Admin-User: <username>' (internal logged-in frontend session)
    Returns:
      (auth_data_dict, None) if authenticated successfully
      (None, (jsonify_error, status_code)) if unauthorized or inactive
    """
    key = (request.headers.get('X-API-Key') or 
           request.headers.get('X-Company-Key') or 
           request.args.get('api_key') or '').strip()

    if not key:
        auth_hdr = request.headers.get('Authorization', '').strip()
        if auth_hdr.lower().startswith('bearer '):
            key = auth_hdr[7:].strip()

    user = None
    if key and users_col is not None:
        user = users_col.find_one({"api_key": key})

    # Internal frontend fallback: If X-Admin-User header is sent by the logged-in frontend
    if not user and users_col is not None:
        admin_u = request.headers.get('X-Admin-User', '').strip().lower()
        if admin_u:
            user = users_col.find_one({"username": admin_u})

    if not user:
        return None, (jsonify({
            "success": False,
            "error": "Unauthorized",
            "message": "Authentication required. Please provide a valid Company API key in the 'X-API-Key' header or 'Authorization: Bearer <API_KEY>'."
        }), 401)

    status = (user.get("status") or "active").lower()
    if status not in ["active", "enabled"]:
        return None, (jsonify({
            "success": False,
            "error": "Forbidden",
            "message": "This company account / API key has been deactivated. Please contact Super Administrator."
        }), 403)

    role = (user.get("role") or "admin").lower()
    school = (user.get("school_college") or "").strip()
    is_superadmin = (role == "superadmin")

    raw_apis = user.get("allowed_apis") or "*"
    if isinstance(raw_apis, str):
        allowed_apis = [s.strip().lower() for s in raw_apis.split(",") if s.strip()]
    elif isinstance(raw_apis, (list, tuple)):
        allowed_apis = [str(s).strip().lower() for s in raw_apis if str(s).strip()]
    else:
        allowed_apis = ["*"]
    if not allowed_apis:
        allowed_apis = ["*"]

    return {
        "username": user.get("username"),
        "name": user.get("name"),
        "role": role,
        "school_college": school,
        "api_key": user.get("api_key", ""),
        "allowed_apis": allowed_apis,
        "is_superadmin": is_superadmin
    }, None


def check_api_permission(auth, required_scope):
    """
    Checks if the client has permission to call this specific API.
    SuperAdmin has global access to all APIs.
    For Company Admins, their API Key must be granted this specific scope in 'allowed_apis'.
    """
    if not auth or auth.get("is_superadmin"):
        return None

    scopes = auth.get("allowed_apis") or ["*"]
    if "*" in scopes or "all" in scopes:
        return None

    if required_scope.lower() not in [s.lower() for s in scopes]:
        company_name = auth.get("school_college") or auth.get("username") or "Your company"
        return jsonify({
            "success": False,
            "error": "Forbidden",
            "scope_required": required_scope,
            "message": f"Access to '{required_scope}' API is not permitted for {company_name}. Please contact the Super Administrator to enable this API for your integration."
        }), 403

    return None

#defines the default employee schedule
DEFAULT_GROUP_RULES = {      
    "group_name": "Default",
    "ecn_code": "",
    "shift_in": "09:00",
    "lunch_in": "13:00",
    "lunch_out": "13:45",
    "shift_out": "18:00",
    "expected_hours": 8
}

#returns the work schedule to use for an employee
def resolve_group_rules(group_name="Default", custom_rules=None):
    if custom_rules and isinstance(custom_rules, dict):                      #custom_rules is a dictionary, it is returned immediately
        return {k: v for k, v in custom_rules.items() if k != "_id"}
    if groups_col is not None:                                               #If the groups collection is available, it searches for the requested group
        r = groups_col.find_one({"group_name": group_name}) or groups_col.find_one({"group_name": "Default"})
        if r:
            return {k: v for k, v in r.items() if k != "_id"}
    return DEFAULT_GROUP_RULES.copy()                                           #returns the copy of default group rules if no group name is found


#complete HTML page embedded inside Python
    # A live clock and date.
    # Check In and Check Out buttons.
    # Lunch In and Lunch Out buttons.
    # An administrator interface for face enrollment.
    # A live camera screen.
    # A status message.
    # JavaScript for sending camera images to Flask

TERMINAL_UI = """
<!DOCTYPE html><html><head><meta charset="UTF-8"><title>MEGA-Ai • Attendance Kiosk</title><meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no"><link rel="manifest" href="/manifest.webmanifest"><meta name="theme-color" content="#4338ca"><meta name="apple-mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-status-bar-style" content="default"><meta name="apple-mobile-web-app-title" content="MEGA-Ai Attendance"><link rel="apple-touch-icon" href="/static/icons/icon-192.png"><link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;700;800&display=swap" rel="stylesheet"><style>
:root { --bg: #f0f4f8; --primary: #4338ca; --secondary: #0ea5e9; --accent: #10b981; --danger: #f43f5e; --text: #1e293b; --clay-shadow: 10px 10px 22px #d1d9e6, -10px -10px 22px #ffffff; --clay-inset: inset 3px 3px 6px rgba(0,0,0,0.03), inset -3px -3px 6px rgba(255,255,255,0.85); }
* { margin:0; padding:0; box-sizing:border-box; font-family:'Outfit',sans-serif; -webkit-tap-highlight-color:transparent; }
html, body { height:100%; min-height:100dvh; width:100%; overflow-x:hidden; overflow-y:auto; background:var(--bg); color:var(--text); display:flex; align-items:center; justify-content:center; }
.kiosk-page { height:100%; min-height:100dvh; max-height:100dvh; width:100%; max-width:480px; margin:auto; display:flex; flex-direction:column; justify-content:space-between; padding:max(14px, env(safe-area-inset-top, 14px)) 16px max(12px, env(safe-area-inset-bottom, 12px)) 16px; box-sizing:border-box; }
.kiosk-header { display:flex; align-items:center; justify-content:space-between; position:relative; min-height:48px; width:100%; padding-top:2px; }
.kiosk-spacer { width:44px; height:44px; }
.kiosk-logo-wrap { flex:1; display:flex; align-items:center; justify-content:center; padding:0 8px; }
.kiosk-logo-img { height:44px; width:auto; max-width:240px; object-fit:contain; }
.kiosk-settings-btn { width:44px; height:44px; background:#fff; border-radius:15px; display:flex; align-items:center; justify-content:center; box-shadow:var(--clay-shadow); cursor:pointer; border:none; color:#64748b; transition:transform 0.15s ease; }
.kiosk-settings-btn:active { transform:scale(0.92); }
.kiosk-body { flex:1; display:flex; flex-direction:column; justify-content:center; gap:clamp(12px, 2vh, 18px); width:100%; margin:auto 0; }
.clock-card { background:#fff; border-radius:30px; padding:clamp(16px, 2.5vh, 24px) 20px; text-align:center; box-shadow:var(--clay-shadow); width:100%; }
#time { font-size:clamp(52px, 7vh, 64px); font-weight:800; color:var(--text); line-height:1.1; letter-spacing:-0.5px; }
#time span { font-size:clamp(18px, 2.4vh, 22px); color:var(--primary); margin-left:6px; font-weight:800; }
#date { color:#64748b; margin-top:6px; font-weight:700; font-size:clamp(13px, 1.8vh, 15px); }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:clamp(12px, 2vh, 16px); width:100%; }
.tile { background:#fff; border-radius:26px; padding:clamp(16px, 2.4vh, 22px) 12px; text-align:center; box-shadow:var(--clay-shadow); cursor:pointer; transition:transform 0.15s ease; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:clamp(110px, 15vh, 132px); }
.tile:active { transform:scale(0.95); }
.tile-icon { width:clamp(46px, 6vh, 52px); height:clamp(46px, 6vh, 52px); margin:0 auto clamp(6px, 1vh, 10px); display:flex; align-items:center; justify-content:center; border-radius:16px; background:#f8fafc; box-shadow:var(--clay-inset); }
.tile-icon svg { width:26px; height:26px; }
.tile-title { font-weight:800; font-size:clamp(14px, 1.9vh, 16px); letter-spacing:0.2px; }
.kiosk-footer { display:flex; align-items:flex-end; justify-content:space-between; min-height:38px; margin-top:4px; padding:4px 2px 0; width:100%; }
.footer-left { display:flex; align-items:center; }
.footer-right { display:flex; flex-direction:column; align-items:flex-end; margin-left:auto; pointer-events:none; user-select:none; text-align:right; }
.footer-ps-logo { height:clamp(22px, 3vh, 26px); width:auto; max-width:115px; object-fit:contain; margin-bottom:2px; display:block; }
.footer-powered { font-size:11px; font-weight:700; color:#64748b; letter-spacing:0.2px; }

/* Responsive on Laptops, Tablets & Desktops: Keep centered kiosk console & 2x2 grid */
@media (min-width: 681px) {
  .kiosk-page { max-width: 490px; padding: 20px 20px 14px; }
  .grid { grid-template-columns: 1fr 1fr; gap: 16px; }
  .tile { min-height: 126px; border-radius: 26px; }
  .clock-card { border-radius: 30px; }
}

@media (max-height: 640px) {
  .kiosk-page { padding: max(8px, env(safe-area-inset-top, 8px)) 14px max(6px, env(safe-area-inset-bottom, 6px)) 14px; }
  .kiosk-body { gap: 10px; }
  .kiosk-logo-img { height: 38px; }
  .kiosk-settings-btn, .kiosk-spacer { width: 38px; height: 38px; }
  .clock-card { padding: 12px 18px; border-radius: 22px; }
  #time { font-size: 46px; }
  #date { font-size: 13px; margin-top: 3px; }
  .grid { gap: 10px; }
  .tile { padding: 14px 8px; border-radius: 20px; min-height: 105px; }
  .tile-icon { width: 42px; height: 42px; margin-bottom: 5px; }
  .tile-icon svg { width: 22px; height: 22px; }
  .tile-title { font-size: 14px; }
  .footer-ps-logo { height: 22px; }
}

@media (max-height: 520px) {
  .kiosk-page { max-height:none; height:auto; min-height:100%; overflow-y:auto; justify-content:flex-start; gap:8px; }
  .clock-card { padding: 10px 14px; }
  #time { font-size: 36px; }
  .tile { padding: 10px 8px; min-height: 90px; }
}
#cameraContainer { position:fixed; inset:0; z-index:100; background:#000; display:none; flex-direction:column; align-items:center; justify-content:space-between; overflow:hidden; user-select:none; }
#video { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; transform:scaleX(-1); z-index:1; }
.cam-overlay { position:absolute; inset:0; background:radial-gradient(circle at center, rgba(0,0,0,0.05) 35%, rgba(0,0,0,0.68) 100%); z-index:2; pointer-events:none; }
.cam-top-bar { position:relative; z-index:10; width:100%; display:flex; justify-content:space-between; align-items:center; padding:24px 22px 10px; box-sizing:border-box; }
.cam-time { font-size:18px; font-weight:800; color:#ffffff; letter-spacing:0.5px; text-shadow:0 2px 8px rgba(0,0,0,0.8); }
.cam-close-btn { width:42px; height:42px; border-radius:50%; background:rgba(15,23,42,0.65); backdrop-filter:blur(8px); border:1px solid rgba(255,255,255,0.25); display:flex; align-items:center; justify-content:center; cursor:pointer; box-shadow:0 4px 14px rgba(0,0,0,0.45); transition:transform 0.15s ease, background 0.15s ease; }
.cam-close-btn:active { transform:scale(0.92); background:rgba(244,63,94,0.7); }
.cam-center-wrap { position:relative; z-index:10; display:flex; flex-direction:column; align-items:center; justify-content:center; margin:auto 0; }
.face-guide-wrap { position:relative; width:280px; height:280px; display:flex; align-items:center; justify-content:center; }
@media (max-height: 680px) { .face-guide-wrap { width:230px; height:230px; } }
.face-ring { width:88%; height:88%; border-radius:50%; border:3.5px solid #00f2fe; box-shadow:0 0 24px rgba(0,242,254,0.7), inset 0 0 16px rgba(0,242,254,0.4); animation:camPulse 2.8s infinite ease-in-out; transition:border-color 0.3s ease, box-shadow 0.3s ease; }
.corner-bracket { position:absolute; width:34px; height:34px; border-color:#00f2fe; border-style:solid; pointer-events:none; transition:border-color 0.3s ease; }
.corner-bracket.top-left { top:0; left:0; border-width:3.5px 0 0 3.5px; border-top-left-radius:10px; }
.corner-bracket.top-right { top:0; right:0; border-width:3.5px 3.5px 0 0; border-top-right-radius:10px; }
.corner-bracket.bottom-left { bottom:0; left:0; border-width:0 0 3.5px 3.5px; border-bottom-left-radius:10px; }
.corner-bracket.bottom-right { bottom:0; right:0; border-width:0 3.5px 3.5px 0; border-bottom-right-radius:10px; }
.face-guide-wrap.success .face-ring { border-color:#10b981; box-shadow:0 0 36px rgba(16,185,129,0.95), inset 0 0 22px rgba(16,185,129,0.55); animation:none; }
.face-guide-wrap.success .corner-bracket { border-color:#10b981; }
.face-guide-wrap.error .face-ring { border-color:#f43f5e; box-shadow:0 0 36px rgba(244,63,94,0.95), inset 0 0 22px rgba(244,63,94,0.55); animation:none; }
.face-guide-wrap.error .corner-bracket { border-color:#f43f5e; }
@keyframes camPulse { 0%, 100% { transform:scale(1); opacity:0.92; } 50% { transform:scale(1.025); opacity:1; box-shadow:0 0 34px rgba(0,242,254,0.9), inset 0 0 22px rgba(0,242,254,0.5); } }
.cam-bottom-panel { position:relative; z-index:10; width:100%; display:flex; flex-direction:column; align-items:center; padding-bottom:28px; gap:12px; }
#scanResultCard { display:none; flex-direction:column; align-items:center; text-align:center; animation:camPop 0.35s cubic-bezier(0.175, 0.885, 0.32, 1.275) forwards; }
@keyframes camPop { 0% { opacity:0; transform:scale(0.85) translateY(12px); } 100% { opacity:1; transform:scale(1) translateY(0); } }
#scannedEmpName { font-size:24px; font-weight:800; color:#ffffff; text-shadow:0 2px 10px rgba(0,0,0,0.95); margin-bottom:4px; letter-spacing:0.3px; }
#scannedStatusText { font-size:15px; font-weight:600; color:#e2e8f0; text-shadow:0 2px 8px rgba(0,0,0,0.85); margin-bottom:12px; }
.success-check-badge { width:44px; height:44px; border-radius:50%; background:#10b981; display:flex; align-items:center; justify-content:center; box-shadow:0 4px 18px rgba(16,185,129,0.65); border:2.5px solid rgba(255,255,255,0.45); }
#status { padding:10px 24px; background:rgba(15,23,42,0.72); backdrop-filter:blur(10px); border:1px solid rgba(255,255,255,0.2); border-radius:50px; font-weight:700; font-size:14px; color:#ffffff; box-shadow:0 6px 20px rgba(0,0,0,0.45); letter-spacing:0.3px; transition:all 0.2s ease; text-align:center; max-width:85%; }
.cam-brand-footer { font-size:16px; font-weight:800; color:#ffffff; letter-spacing:0.8px; opacity:0.95; text-shadow:0 2px 8px rgba(0,0,0,0.85); margin-top:2px; }
#admin { position:fixed; inset:0; background:rgba(240,244,248,0.96); display:none; flex-direction:column; align-items:center; z-index:200; padding:24px 16px; overflow-y:auto; -webkit-overflow-scrolling:touch; box-sizing:border-box; }
.card { background:#fff; padding:30px 24px; border-radius:36px; width:100%; max-width:400px; text-align:center; box-shadow:var(--clay-shadow); }
input { width:100%; padding:20px; border-radius:20px; border:none; background:#f1f5f9; box-shadow:var(--clay-inset); font-size:18px; margin:20px 0; text-align:center; outline:none; }
.btn { width:100%; padding:20px; background:var(--primary); color:#fff; border:none; border-radius:20px; font-weight:800; cursor:pointer; }
.staff-dd-wrap { position:relative; width:100%; margin:6px 0 6px; }
.staff-dd-btn { width:100%; padding:13px 40px 13px 14px; border-radius:14px; border:1.5px solid #bae6fd; background:#f0f9ff; font-size:13px; font-weight:700; color:#0369a1; text-align:left; cursor:pointer; display:flex; align-items:center; justify-content:space-between; outline:none; transition:border-color 0.15s ease, box-shadow 0.15s ease; }
.staff-dd-btn.open { border-color:#0284c7; box-shadow:0 0 0 3px rgba(2,132,199,0.12); background:#fff; }
.staff-dd-btn-text { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; padding-right:18px; }
.staff-dd-clear { position:absolute; right:34px; top:50%; transform:translateY(-50%); width:22px; height:22px; border-radius:50%; background:#e2e8f0; color:#64748b; font-size:12px; font-weight:800; display:none; align-items:center; justify-content:center; cursor:pointer; z-index:2; }
.staff-dd-arrow { position:absolute; right:12px; top:50%; transform:translateY(-50%); pointer-events:none; color:#0369a1; transition:transform 0.15s ease; }
.staff-dd-wrap.is-open .staff-dd-arrow { transform:translateY(-50%) rotate(180deg); }
.staff-dd-panel { position:absolute; left:0; right:0; top:calc(100% + 6px); background:#ffffff; border:1.5px solid #bae6fd; border-radius:16px; box-shadow:0 12px 28px rgba(15,23,42,0.16); z-index:50; display:none; flex-direction:column; overflow:hidden; }
.staff-dd-panel.open { display:flex; }
.staff-dd-search-box { position:relative; padding:8px; background:#f8fafc; border-bottom:1px solid #e2e8f0; }
.staff-dd-search-input { width:100%; margin:0 !important; padding:10px 34px 10px 12px !important; border-radius:10px !important; border:1px solid #cbd5e1 !important; background:#ffffff !important; box-shadow:none !important; font-size:13px !important; font-weight:600; color:#1e293b; text-align:left !important; outline:none; }
.staff-dd-search-input:focus { border-color:#0284c7 !important; }
.staff-dd-list { max-height:210px; overflow-y:auto; -webkit-overflow-scrolling:touch; padding:4px; }
.staff-dd-item { padding:10px 12px; border-radius:10px; font-size:13px; font-weight:700; color:#1e293b; cursor:pointer; display:flex; align-items:center; gap:8px; transition:background 0.12s ease; }
.staff-dd-item:hover { background:#f0f9ff; color:#0369a1; }
.staff-dd-item.selected { background:#e0f2fe; color:#0369a1; }
.staff-dd-id { font-size:11px; font-weight:800; color:#0284c7; background:#e0f2fe; padding:2px 7px; border-radius:6px; flex-shrink:0; }
.staff-dd-empty { padding:14px 12px; font-size:12px; font-weight:700; color:#94a3b8; text-align:center; }
</style></head><body>
<div class="kiosk-page">
  <header class="kiosk-header">
    <div class="kiosk-spacer"></div>
    <div class="kiosk-logo-wrap">
      <img src="/static/mega_ai_logo.png" alt="MEGA-Ai ATTENDANCE" class="kiosk-logo-img">
    </div>
    <button class="kiosk-settings-btn" onclick="openAdmin()" title="Admin Settings">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2.5"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
    </button>
  </header>
  <main class="kiosk-body">
    <div class="clock-card">
      <div id="time">00:00<span>PM</span></div>
      <div id="date" style="color:#64748b;margin-top:6px;font-weight:700;">WELCOME</div>
    </div>
    <div class="grid">
      <div class="tile" onclick="setMode('IN')">
        <div class="tile-icon" style="color:var(--primary);"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4M10 17l5-5-5-5M13.8 12H3"/></svg></div>
        <div class="tile-title">Check In</div>
      </div>
      <div class="tile" onclick="setMode('OUT')">
        <div class="tile-icon" style="color:var(--secondary);"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M19.8 12H9"/></svg></div>
        <div class="tile-title">Check Out</div>
      </div>
      <div class="tile" onclick="setMode('LUNCH_IN')">
        <div class="tile-icon" style="color:#f59e0b;"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M3 2v7c0 1.1.9 2 2 2h4a2 2 0 0 0 2-2V2M7 2v20M21 15V2a5 5 0 0 0-5 5v6c0 1.1.9 2 2 2h3Z"/></svg></div>
        <div class="tile-title">Lunch In</div>
      </div>
      <div class="tile" onclick="setMode('LUNCH_OUT')">
        <div class="tile-icon" style="color:#ec4899;"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg></div>
        <div class="tile-title">Lunch Out</div>
      </div>
    </div>
  </main>
  <footer class="kiosk-footer">
    <div class="footer-left">
      <button id="pwaInstallBtn" onclick="installPWA()" title="Install App" style="display:none;align-items:center;gap:6px;padding:8px 14px;background:#fff;border-radius:12px;border:none;box-shadow:var(--clay-shadow);font-size:12px;font-weight:800;color:var(--primary);cursor:pointer;transition:transform 0.15s ease;">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        <span id="pwaInstallText">Install App</span>
      </button>
    </div>
    <div class="footer-right">
      <img src="/static/pocketstore_logo.png" alt="PocketStore" class="footer-ps-logo">
      <span class="footer-powered">Powered by: MegaScale</span>
    </div>
  </footer>
</div>
<div id="admin">
<div id="adminWrapper" style="margin:auto 0;width:100%;max-width:400px;display:flex;flex-direction:column;align-items:center;">
<div style="display:flex;justify-content:center;align-items:center;margin-bottom:14px;width:100%;"><img src="/static/mega_ai_logo.png" alt="MEGA-Ai ATTENDANCE" style="height:46px;width:auto;max-width:260px;object-fit:contain;"></div>
<div class="card" id="adminLoginCard">
<div style="width:50px;height:50px;margin:0 auto 12px;background:#eef2ff;color:var(--primary);border-radius:18px;display:flex;align-items:center;justify-content:center;"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg></div>
<h2 style="font-size:24px;font-weight:800;color:var(--text);margin-bottom:4px;">Admin Access</h2>
<p style="color:#64748b;font-size:13px;font-weight:600;margin-bottom:12px;">Login with PocketStore admin credentials</p>
<div id="adminLoginErr" style="color:var(--danger);font-size:13px;font-weight:700;margin-bottom:8px;display:none;"></div>
<input type="text" id="adminUser" placeholder="Admin Email / Username" autocomplete="off" autocorrect="off" autocapitalize="none" style="margin:8px 0;" onkeydown="if(event.key==='Enter') document.getElementById('adminPass').focus()">
<div style="position:relative;margin:8px 0 20px;">
  <input type="password" id="adminPass" placeholder="Admin Password" style="margin:0;padding-left:45px;padding-right:45px;width:100%;" onkeydown="if(event.key==='Enter') verifyAdmin()">
  <span onclick="toggleAdminPassVisibility()" title="Show/Hide Password" style="position:absolute;right:14px;top:50%;transform:translateY(-50%);cursor:pointer;color:#94a3b8;display:flex;align-items:center;justify-content:center;user-select:none;z-index:10;width:32px;height:32px;">
    <svg id="passEyeIcon" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
      <circle cx="12" cy="12" r="3"/>
    </svg>
  </span>
</div>
<button class="btn" id="loginBtn" onclick="verifyAdmin()">Login</button>
<p onclick="closeAdmin()" style="margin-top:20px;color:var(--danger);cursor:pointer;font-weight:700;">Cancel</p>
</div>

<div class="card" id="adminEnrollCard" style="display:none;">
<div style="width:50px;height:50px;margin:0 auto 12px;background:#ecfdf5;color:var(--accent);border-radius:18px;display:flex;align-items:center;justify-content:center;"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg></div>
<h2 style="font-size:24px;font-weight:800;color:var(--text);margin-bottom:4px;">Employe Enroll Face</h2>
<div style="display:flex;justify-content:space-between;align-items:center;margin:8px 0 14px;padding:8px 12px;background:#f8fafc;border-radius:14px;box-shadow:var(--clay-inset);">
  <p id="adminBadge" style="color:#64748b;font-size:12px;font-weight:700;margin:0;"></p>
  <button onclick="adminLogout()" title="Logout Admin Session" style="background:transparent;color:#ef4444;border:none;padding:4px 6px;font-size:13px;font-weight:700;cursor:pointer;display:inline-flex;align-items:center;gap:6px;">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
    <span>Log out</span>
  </button>
</div>
<div id="adminEnrollErr" style="color:var(--danger);font-size:13px;font-weight:700;margin-bottom:8px;display:none;"></div>
<div style="margin:6px 0 12px;text-align:left;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:8px;flex-wrap:wrap;">
    <label style="font-size:11px;font-weight:800;color:#0284c7;text-transform:uppercase;letter-spacing:0.5px;">PocketStore Staff</label>
    <span id="kioskActiveDeviceBadge" style="font-size:11px;font-weight:700;color:#475569;background:#f1f5f9;padding:3px 9px;border-radius:8px;"></span>
  </div>
  <div id="staffDropdownWrap" class="staff-dd-wrap">
    <button type="button" id="staffDropdownBtn" class="staff-dd-btn" onclick="toggleStaffDropdown(event)">
      <span id="staffDropdownText" class="staff-dd-btn-text">-- Choose PocketStore Employee --</span>
    </button>
    <span id="clearStaffSelectionBtn" class="staff-dd-clear" onclick="clearStaffSelection(event)" title="Clear selection">✕</span>
    <svg class="staff-dd-arrow" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
    <div id="staffDropdownPanel" class="staff-dd-panel" onclick="event.stopPropagation()">
      <div class="staff-dd-search-box">
        <input type="text" id="staffSearchInput" class="staff-dd-search-input" placeholder="🔍 Search by ID or Name..." oninput="filterStaffList()" onkeydown="handleStaffSearchKey(event)" autocomplete="off" autocorrect="off" autocapitalize="none">
        <span id="clearStaffSearchBtn" onclick="clearStaffSearch(event)" title="Clear search" style="position:absolute;right:14px;top:50%;transform:translateY(-50%);cursor:pointer;color:#94a3b8;font-size:13px;font-weight:800;display:none;width:22px;height:22px;line-height:22px;text-align:center;border-radius:50%;background:#f1f5f9;">✕</span>
      </div>
      <div id="staffDropdownList" class="staff-dd-list">
        <div class="staff-dd-empty">Loading staff...</div>
      </div>
    </div>
  </div>
  <div style="display:flex;justify-content:space-between;align-items:center;margin-top:5px;padding:0 2px;">
    <div id="kioskBranchLabel" style="font-size:11px;font-weight:700;color:#0284c7;"></div>
    <div id="staffCountBadge" style="font-size:11px;font-weight:700;color:#64748b;"></div>
  </div>
</div>
<input type="hidden" id="name" value="">
<input type="hidden" id="empGroup" value="Default">
<button class="btn" onclick="startReg()">Begin Scan</button>
<p onclick="closeAdmin()" style="margin-top:20px;color:var(--danger);cursor:pointer;font-weight:700;">Cancel</p>
</div>
<div style="margin-top:14px;display:flex;align-items:center;justify-content:center;gap:8px;pointer-events:none;user-select:none;">
  <img src="/static/pocketstore_logo.png" alt="PocketStore" style="height:22px;width:auto;max-width:95px;object-fit:contain;">
  <span style="font-size:11px;font-weight:700;color:#64748b;">• Powered by: MegaScale</span>
</div>
</div>
</div>
<div id="pwaHelpModal" style="position:fixed;inset:0;background:rgba(240,244,248,0.95);display:none;align-items:center;justify-content:center;z-index:250;padding:20px;">
  <div class="card" style="max-width:380px;text-align:center;">
    <div style="width:50px;height:50px;margin:0 auto 12px;background:#eef2ff;color:var(--primary);border-radius:18px;display:flex;align-items:center;justify-content:center;"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></div>
    <h3 style="font-size:20px;font-weight:800;color:var(--text);margin-bottom:8px;">Install App</h3>
    <div style="color:#64748b;font-size:13px;font-weight:600;line-height:1.6;margin-bottom:16px;text-align:left;">
      <p style="margin-bottom:8px;">• <b>Desktop:</b> Click the Install icon in the browser address bar (top right).</p>
      <p style="margin-bottom:8px;">• <b>Android:</b> Tap browser menu (⋮) -> <b>Install app</b> or <b>Add to Home screen</b>.</p>
      <p>• <b>iPhone/iPad:</b> Tap <b>Share</b> in Safari -> <b>Add to Home Screen</b> ⊞.</p>
    </div>
    <button class="btn" onclick="closePWAHelpModal()">Got it</button>
  </div>
</div>
<div id="cameraContainer">
  <video id="video" autoplay playsinline muted></video>
  <div class="cam-overlay"></div>
  <div class="cam-top-bar">
    <div id="camTime" class="cam-time">10:33 AM</div>
    <div class="cam-close-btn" onclick="closeCam()" title="Close">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
    </div>
  </div>
  <div class="cam-center-wrap">
    <div id="faceGuideWrap" class="face-guide-wrap">
      <div class="corner-bracket top-left"></div>
      <div class="corner-bracket top-right"></div>
      <div class="corner-bracket bottom-left"></div>
      <div class="corner-bracket bottom-right"></div>
      <div class="face-ring"></div>
    </div>
  </div>
  <div class="cam-bottom-panel">
    <div id="scanResultCard">
      <h2 id="scannedEmpName"></h2>
      <p id="scannedStatusText">Marked attendance</p>
      <div id="scanResultBadge" class="success-check-badge">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
      </div>
    </div>
    <div id="status">Scanning...</div>
    <div class="cam-brand-footer" style="display:flex;justify-content:center;"><span style="background:rgba(255,255,255,0.92);padding:4px 12px;border-radius:12px;display:inline-flex;align-items:center;box-shadow:0 2px 10px rgba(0,0,0,0.35);"><img src="/static/pocketstore_logo.png" alt="PocketStore" style="height:18px;width:auto;object-fit:contain;"></span></div>
  </div>
</div>
<script>
function updateClock() { const now = new Date(); let h=now.getHours(), m=now.getMinutes(), ap=h>=12?'PM':'AM'; h=h%12||12; m=m<10?'0'+m:m; document.getElementById('time').innerHTML=`${h}:${m}<span>${ap}</span>`; document.getElementById('date').innerText=now.toLocaleDateString('en-US',{weekday:'long',month:'long',day:'numeric'}); const ct=document.getElementById('camTime'); if(ct) ct.innerText=`${h}:${m} ${ap}`; } setInterval(updateClock,1000); updateClock();
let isCam=false, proc=false, scanLocked=false, mode='IN', kMode='scan', stream=null, currentAdminSchool='', regAttempts=0, scanTimer=null, camSessionId=0, lastGuidanceMsg='', lastGuidanceAt=0, notRegAttempts=0, spoofAttempts=0; const video=document.getElementById('video'), stat=document.getElementById('status');
const CHECK_ICON_SVG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
const ALERT_ICON_SVG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
function clearScanTimer() {
    if(scanTimer) { clearTimeout(scanTimer); scanTimer = null; }
}
function scheduleNextScan(delayMs = 1500) {
    clearScanTimer();
    if(!isCam || scanLocked || kMode !== 'scan') return;
    const sess = camSessionId;
    scanTimer = setTimeout(() => {
        if(isCam && !proc && !scanLocked && kMode === 'scan' && sess === camSessionId) {
            action('scan');
        }
    }, delayMs);
}
function speak(t) {
    try {
        if(window.speechSynthesis && t) {
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(new SpeechSynthesisUtterance(t));
        }
    } catch(e) {}
}
function speakGuidance(t) {
    if(!t || !window.speechSynthesis) return;
    const now = Date.now();
    if(window.speechSynthesis.speaking) return;
    if(t === lastGuidanceMsg && (now - lastGuidanceAt) < 3500) return;
    lastGuidanceMsg = t;
    lastGuidanceAt = now;
    try {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(t));
    } catch(e) {}
}
function speakAndFinish(text, sessionAtStart, onDone) {
    let finished = false;
    let speechDone = false;
    let minTimeDone = false;
    let safetyTimer = null;
    let minTimer = null;

    const complete = () => {
        if(finished) return;
        if(speechDone && minTimeDone) {
            finished = true;
            if(safetyTimer) clearTimeout(safetyTimer);
            if(minTimer) clearTimeout(minTimer);
            if(sessionAtStart === camSessionId && typeof onDone === 'function') {
                onDone();
            }
        }
    };

    minTimer = setTimeout(() => {
        minTimeDone = true;
        complete();
    }, 1800);

    const maxWait = Math.min(6000, Math.max(3200, ((text || '').length * 95) + 1200));
    safetyTimer = setTimeout(() => {
        speechDone = true;
        minTimeDone = true;
        complete();
    }, maxWait);

    try {
        if(window.speechSynthesis && text) {
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance(text);
            utter.onend = () => { speechDone = true; complete(); };
            utter.onerror = () => { speechDone = true; complete(); };
            window.speechSynthesis.speak(utter);
        } else {
            speechDone = true;
            complete();
        }
    } catch(e) {
        speechDone = true;
        complete();
    }
}
function resetCamUI() {
    const resCard = document.getElementById('scanResultCard');
    if(resCard) resCard.style.display = 'none';
    const ring = document.getElementById('faceGuideWrap');
    if(ring) { ring.classList.remove('success', 'error'); }
    const badge = document.getElementById('scanResultBadge');
    if(badge) {
        badge.style.background = '#10b981';
        badge.style.boxShadow = '0 4px 18px rgba(16,185,129,0.65)';
        badge.innerHTML = CHECK_ICON_SVG;
    }
    if(stat) { stat.style.display = 'inline-block'; stat.innerText = 'Scanning...'; }
}
async function startCam() {
    try {
        if(stream) { stream.getTracks().forEach(t=>t.stop()); stream=null; }
        const fn = (navigator.mediaDevices && navigator.mediaDevices.getUserMedia)
            ? (c) => navigator.mediaDevices.getUserMedia(c)
            : (navigator.getUserMedia || navigator.webkitGetUserMedia)
                ? (c) => new Promise((res, rej) => (navigator.getUserMedia || navigator.webkitGetUserMedia).call(navigator, c, res, rej))
                : null;
        if(!fn) throw new Error("HTTP_BLOCKED");
        try {
            stream = await fn({video:{facingMode:"user"}});
        } catch(err1) {
            stream = await fn({video:true});
        }
        video.srcObject = stream;
        video.muted = true;
        video.playsInline = true;
        try { await video.play(); } catch(pErr) {}
        stat.innerText = "Scanning...";
        return true;
    } catch(e) {
        console.error("Camera Error detail:", e);
        if(e.message === "HTTP_BLOCKED" || !window.isSecureContext) {
            stat.innerHTML = "Camera Blocked by Browser<br><small style='font-size:12px;color:#64748b;font-weight:600;'>Phone browser HTTP par camera block karta hai.<br>Phone Chrome me <b>chrome://flags</b> enable karein.</small>";
        } else if(e.name === "NotFoundError" || e.name === "DevicesNotFoundError") {
            stat.innerHTML = "No Camera Found<br><small style='font-size:12px;color:#64748b;font-weight:600;'>Is device par camera nahi mila.</small>";
        } else if(e.name === "NotAllowedError" || e.name === "PermissionDeniedError") {
            stat.innerHTML = "Camera Permission Blocked<br><small style='font-size:12px;color:#64748b;font-weight:600;'>Browser address bar me Camera Allow karein.</small>";
        } else {
            stat.innerText = "Camera Error: " + (e.message || e.name || "Blocked");
        }
        return false;
    }
}
async function setMode(m) {
    camSessionId++;
    clearScanTimer();
    try { if(window.speechSynthesis) { window.speechSynthesis.cancel(); window.speechSynthesis.resume(); } } catch(e) {}
    mode=m; kMode='scan'; isCam=true; proc=false; scanLocked=false; lastGuidanceMsg=''; lastGuidanceAt=0; notRegAttempts=0; spoofAttempts=0;
    resetCamUI();
    document.getElementById('cameraContainer').style.display='flex';
    stat.innerText="Scanning...";
    const sess = camSessionId;
    const camOk = await startCam();
    if(camOk && isCam && !scanLocked && kMode==='scan' && sess === camSessionId) {
        scheduleNextScan(900);
    }
}
function closeCam() {
    camSessionId++;
    clearScanTimer();
    isCam=false; proc=false; scanLocked=false; lastGuidanceMsg=''; lastGuidanceAt=0; notRegAttempts=0; spoofAttempts=0;
    try { if(window.speechSynthesis) window.speechSynthesis.cancel(); } catch(e) {}
    document.getElementById('cameraContainer').style.display='none';
    if(stream) { try{stream.getTracks().forEach(t=>t.stop());}catch(e){} stream=null; }
    resetCamUI();
}
function getKioskAdminSession() {
    try {
        const s = localStorage.getItem('vibeid_kiosk_admin');
        if (!s) return null;
        const parsed = JSON.parse(s);
        if (parsed && parsed.username) return parsed;
    } catch(e) {}
    return null;
}
function toggleAdminPassVisibility() {
    const input = document.getElementById('adminPass');
    const icon = document.getElementById('passEyeIcon');
    if (!input || !icon) return;
    if (input.type === 'password') {
        input.type = 'text';
        icon.innerHTML = '<path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/>';
        icon.setAttribute('stroke', '#4f46e5');
    } else {
        input.type = 'password';
        icon.innerHTML = '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>';
        icon.setAttribute('stroke', '#94a3b8');
    }
}
function resetAdminPassEye() {
    const input = document.getElementById('adminPass');
    const icon = document.getElementById('passEyeIcon');
    if (input) input.type = 'password';
    if (icon) {
        icon.innerHTML = '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>';
        icon.setAttribute('stroke', '#94a3b8');
    }
}
function openAdmin() {
    document.getElementById('name').value = '';
    if(document.getElementById('adminLoginErr')) document.getElementById('adminLoginErr').style.display = 'none';
    if(document.getElementById('adminEnrollErr')) document.getElementById('adminEnrollErr').style.display = 'none';
    const session = getKioskAdminSession();
    if (session) {
        currentAdminSchool = session.school_college || '';
        document.getElementById('adminLoginCard').style.display = 'none';
        document.getElementById('adminEnrollCard').style.display = 'block';
        const adminName = session.name || session.username;
        const school = currentAdminSchool ? ` • ${currentAdminSchool}` : '';
        document.getElementById('adminBadge').innerText = currentAdminSchool || 'PocketStore';
        const sInp = document.getElementById('staffSearchInput');
        if(sInp) sInp.value = '';
        const clrBtn = document.getElementById('clearStaffSearchBtn');
        if(clrBtn) clrBtn.style.display = 'none';
        clearStaffSelection();
        closeStaffDropdown();
        loadGroups();
        loadPocketStoreStaff();
        document.getElementById('admin').style.display = 'flex';
    } else {
        document.getElementById('adminUser').value = '';
        document.getElementById('adminPass').value = '';
        resetAdminPassEye();
        document.getElementById('adminLoginCard').style.display = 'block';
        document.getElementById('adminEnrollCard').style.display = 'none';
        document.getElementById('admin').style.display = 'flex';
        setTimeout(()=>{ try{ document.getElementById('adminUser').focus(); }catch(e){} }, 100);
    }
}
function closeAdmin() { closeStaffDropdown(); document.getElementById('admin').style.display='none'; }
function adminLogout() {
    localStorage.removeItem('vibeid_kiosk_admin');
    currentAdminSchool = '';
    document.getElementById('name').value = '';
    document.getElementById('adminUser').value = '';
    document.getElementById('adminPass').value = '';
    resetAdminPassEye();
    document.getElementById('adminEnrollCard').style.display = 'none';
    document.getElementById('adminLoginCard').style.display = 'block';
    if(document.getElementById('adminLoginErr')) document.getElementById('adminLoginErr').style.display = 'none';
    setTimeout(()=>{ try{ document.getElementById('adminUser').focus(); }catch(e){} }, 100);
}
async function loadGroups() {
    const grp = document.getElementById('empGroup');
    if(!grp) return;
    try {
        const session = getKioskAdminSession();
        const headers = {};
        const params = [];
        if (currentAdminSchool) params.push(`school_college=${encodeURIComponent(currentAdminSchool)}`);
        if (session) {
            if (session.api_key) {
                headers['X-API-Key'] = session.api_key;
                params.push(`api_key=${encodeURIComponent(session.api_key)}`);
            }
            if (session.username) headers['X-Admin-User'] = session.username;
        }
        let url = '/api/groups';
        if (params.length) url += '?' + params.join('&');
        const res = await fetch(url, { headers });
        const list = await res.json();
        grp.innerHTML = '';
        if(Array.isArray(list) && list.length > 0) {
            list.forEach(g => {
                const opt = document.createElement('option');
                opt.value = g.group_name;
                opt.innerText = g.group_name;
                grp.appendChild(opt);
            });
        } else {
            grp.innerHTML = '<option value="Default">Default</option>';
        }
    } catch(e) {
        grp.innerHTML = '<option value="Default">Default</option>';
    }
}
let selectedPocketStaff = null;
let allPocketStaff = [];
let filteredPocketStaff = [];
let currentStaffBranch = '';

// Format branch label: "2" -> "Branch 2", "branch 2" -> "Branch 2", "All Organizations" -> "All Branches"
function fmtBranch(b) {
    if (!b) return '';
    const bl = String(b).toLowerCase().trim();
    if (bl === 'all organizations' || bl === 'all') return 'All Branches';
    return bl.startsWith('branch') ? String(b).trim() : `Branch ${String(b).trim()}`;
}

function openStaffDropdown() {
    const wrap = document.getElementById('staffDropdownWrap');
    const btn = document.getElementById('staffDropdownBtn');
    const panel = document.getElementById('staffDropdownPanel');
    const sInp = document.getElementById('staffSearchInput');
    if(wrap) wrap.classList.add('is-open');
    if(btn) btn.classList.add('open');
    if(panel) panel.classList.add('open');
    setTimeout(() => { try { if(sInp) sInp.focus(); } catch(e) {} }, 50);
}

function closeStaffDropdown() {
    const wrap = document.getElementById('staffDropdownWrap');
    const btn = document.getElementById('staffDropdownBtn');
    const panel = document.getElementById('staffDropdownPanel');
    if(wrap) wrap.classList.remove('is-open');
    if(btn) btn.classList.remove('open');
    if(panel) panel.classList.remove('open');
}

function toggleStaffDropdown(e) {
    if(e) e.stopPropagation();
    const panel = document.getElementById('staffDropdownPanel');
    if(panel && panel.classList.contains('open')) {
        closeStaffDropdown();
    } else {
        openStaffDropdown();
    }
}

document.addEventListener('click', (e) => {
    const wrap = document.getElementById('staffDropdownWrap');
    if(wrap && !wrap.contains(e.target)) {
        closeStaffDropdown();
    }
});

function selectPocketStaffItem(info) {
    selectedPocketStaff = info;
    const nameInput = document.getElementById('name');
    if(nameInput) nameInput.value = info ? info.name : '';
    const txt = document.getElementById('staffDropdownText');
    const clrSel = document.getElementById('clearStaffSelectionBtn');
    const err = document.getElementById('adminEnrollErr');
    if(err) err.style.display = 'none';
    if(info) {
        if(txt) txt.innerText = `[${info.emp_id}] ${info.name}`;
        if(clrSel) clrSel.style.display = 'flex';
    } else {
        if(txt) txt.innerText = '-- Choose PocketStore Employee --';
        if(clrSel) clrSel.style.display = 'none';
    }
    closeStaffDropdown();
    const sInp = document.getElementById('staffSearchInput');
    const q = (sInp ? sInp.value : '').trim();
    renderStaffOptions(filteredPocketStaff.length || q ? filteredPocketStaff : allPocketStaff, q);
}

function clearStaffSelection(e) {
    if(e) e.stopPropagation();
    selectedPocketStaff = null;
    const nameInput = document.getElementById('name');
    if(nameInput) nameInput.value = '';
    const txt = document.getElementById('staffDropdownText');
    if(txt) txt.innerText = '-- Choose PocketStore Employee --';
    const clrSel = document.getElementById('clearStaffSelectionBtn');
    if(clrSel) clrSel.style.display = 'none';
    const sInp = document.getElementById('staffSearchInput');
    const q = (sInp ? sInp.value : '').trim();
    renderStaffOptions(filteredPocketStaff.length || q ? filteredPocketStaff : allPocketStaff, q);
}

function renderStaffOptions(list, query = '') {
    const listEl = document.getElementById('staffDropdownList');
    const dev = getActiveKioskDeviceId();
    const branchLabel = document.getElementById('kioskBranchLabel');
    const badge = document.getElementById('staffCountBadge');

    filteredPocketStaff = Array.isArray(list) ? list : [];
    if(branchLabel) branchLabel.innerText = fmtBranch(currentStaffBranch);
    if(badge) badge.innerText = `${filteredPocketStaff.length} employee${filteredPocketStaff.length === 1 ? '' : 's'}${query ? ' found' : ''}`;

    if(!listEl) return;
    listEl.innerHTML = '';

    if(filteredPocketStaff.length === 0) {
        const emptyDiv = document.createElement('div');
        emptyDiv.className = 'staff-dd-empty';
        emptyDiv.innerText = 'No matching employee found';
        listEl.appendChild(emptyDiv);
        return;
    }

    filteredPocketStaff.forEach(s => {
        const sName = (s.name || '').trim();
        const sBranch = (s.branch || currentStaffBranch || '').trim();
        const sEcn = String(s.ecn_code || s.id || s.staff_id || '').trim();
        const info = { emp_id: s.emp_id, ecn_code: sEcn, name: sName, branch: sBranch, device_id: dev };

        const item = document.createElement('div');
        item.className = 'staff-dd-item';
        if(selectedPocketStaff && ((sEcn && selectedPocketStaff.ecn_code == sEcn) || selectedPocketStaff.emp_id == s.emp_id)) {
            item.classList.add('selected');
        }

        const leftWrap = document.createElement('div');
        leftWrap.style.cssText = 'display:flex;flex-direction:column;min-width:0;flex:1;';

        const nameSpan = document.createElement('span');
        nameSpan.style.cssText = 'font-weight:700;color:#0f172a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;';
        nameSpan.innerText = sName;

        const subSpan = document.createElement('span');
        subSpan.style.cssText = 'font-size:11px;color:#64748b;margin-top:2px;';
        subSpan.innerText = `ID: ${s.emp_id || ''}${sBranch ? ' • ' + fmtBranch(sBranch) : ''}`;

        leftWrap.appendChild(nameSpan);
        leftWrap.appendChild(subSpan);

        const statusBadge = document.createElement('span');
        const isReg = Boolean(s.is_registered);
        statusBadge.innerText = isReg ? 'Registered' : 'New';
        statusBadge.style.cssText = isReg
            ? 'font-size:11px;font-weight:700;padding:3px 10px;border-radius:999px;background:#dcfce7;color:#15803d;flex-shrink:0;margin-left:8px;'
            : 'font-size:11px;font-weight:700;padding:3px 10px;border-radius:999px;background:#e0e7ff;color:#4338ca;flex-shrink:0;margin-left:8px;';

        item.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;';
        item.appendChild(leftWrap);
        item.appendChild(statusBadge);
        item.onclick = (ev) => {
            ev.stopPropagation();
            selectPocketStaffItem(info);
        };
        listEl.appendChild(item);
    });
}

function filterStaffList() {
    const inp = document.getElementById('staffSearchInput');
    const q = (inp ? inp.value : '').trim().toLowerCase();
    const clearBtn = document.getElementById('clearStaffSearchBtn');
    if(clearBtn) clearBtn.style.display = q ? 'block' : 'none';

    if(!q) {
        renderStaffOptions(allPocketStaff);
        return;
    }

    const filtered = allPocketStaff.filter(s => {
        const idStr = String(s.emp_id || '').toLowerCase();
        const nameStr = String(s.name || '').toLowerCase();
        return idStr.includes(q) || nameStr.includes(q);
    });

    renderStaffOptions(filtered, q);
}

function clearStaffSearch(e) {
    if(e) e.stopPropagation();
    const inp = document.getElementById('staffSearchInput');
    if(inp) {
        inp.value = '';
        inp.focus();
    }
    filterStaffList();
}

function handleStaffSearchKey(e) {
    if(e.key === 'Escape') {
        closeStaffDropdown();
        return;
    }
    if(e.key === 'Enter') {
        e.preventDefault();
        if(filteredPocketStaff.length > 0) {
            const s = filteredPocketStaff[0];
            const dev = getActiveKioskDeviceId();
            selectPocketStaffItem({
                emp_id: s.emp_id,
                name: (s.name || '').trim(),
                branch: (s.branch || currentStaffBranch || '').trim(),
                device_id: dev
            });
        }
    }
}

async function registerKioskDeviceBranch(devId) {
    const session = getKioskAdminSession();
    if (!session || !devId) return;
    const headers = {'Content-Type': 'application/json'};
    if (session.api_key) headers['X-API-Key'] = session.api_key;
    if (session.username) headers['X-Admin-User'] = session.username;
    try {
        await fetch('/api/devices/register', {
            method: 'POST',
            headers,
            body: JSON.stringify({
                device_id: devId,
                branch: session.branch || currentAdminSchool || ''
            })
        });
    } catch(e) {}
}

function getActiveKioskDeviceId() {
    try {
        return (localStorage.getItem('vibeid_kiosk_device_id') || 'DEVICE-01').trim() || 'DEVICE-01';
    } catch(e) {
        return 'DEVICE-01';
    }
}

async function refreshActiveDeviceDisplay(branchParam, devId) {
    const candidateDev = (devId || getActiveKioskDeviceId() || '').trim();
    const adminEl = document.getElementById('kioskActiveDeviceBadge');
    let resolvedDevId = candidateDev || 'DEVICE-01';
    try {
        const qs = new URLSearchParams();
        if (candidateDev) qs.set('device_id', candidateDev);
        if (branchParam) qs.set('branch', branchParam);
        const res = await fetch(`/api/devices/current?${qs.toString()}`);
        const data = await res.json();
        if (data && data.success) {
            if (data.registered && data.device_id) {
                resolvedDevId = data.device_id;
                try { localStorage.setItem('vibeid_kiosk_device_id', resolvedDevId); } catch(e) {}
                const namePart = data.device_name ? `${data.device_name} (${data.device_id})` : data.device_id;
                const imeiPart = data.imei ? ` • IMEI ${data.imei}` : '';
                const branchPart = data.branch ? ` • ${data.branch}` : '';
                const statusPart = (Number(data.is_active) === 0) ? ' [Inactive]' : '';
                if (adminEl) adminEl.innerText = `${namePart}${imeiPart}${branchPart}${statusPart}`;
            } else {
                resolvedDevId = '';
                try { localStorage.removeItem('vibeid_kiosk_device_id'); } catch(e) {}
                if (adminEl) adminEl.innerText = data.branch ? `No active device registered (${data.branch})` : 'No active device registered';
            }
        }
    } catch(e) {
        if (adminEl && !adminEl.innerText) adminEl.innerText = resolvedDevId;
    }
    return resolvedDevId;
}

async function loadPocketStoreStaff() {
    const session = getKioskAdminSession();
    // branchParam: use session.branch ("Branch 2") or fallback to currentAdminSchool
    const branchParam = (session && session.branch) ? session.branch : (currentAdminSchool || '');
    // Set currentStaffBranch immediately from session so label is always correct
    currentStaffBranch = branchParam || '';
    const prevDev = getActiveKioskDeviceId();
    const dev = await refreshActiveDeviceDisplay(branchParam, prevDev) || 'DEVICE-01';
    const listEl = document.getElementById('staffDropdownList');
    const branchLabel = document.getElementById('kioskBranchLabel');
    if(listEl) listEl.innerHTML = '<div class="staff-dd-empty">Loading staff...</div>';
    // Show branch label immediately while loading
    if(branchLabel) branchLabel.innerText = fmtBranch(currentStaffBranch);
    try {
        let url = `/api/pocketstore/staff?`;
        const isAll = !branchParam || branchParam.toLowerCase() === 'all organizations' || branchParam.toLowerCase() === 'all';
        if (!isAll) {
            url += `branch=${encodeURIComponent(branchParam)}&`;
        }
        url += `device_id=${encodeURIComponent(dev)}`;
        const res = await fetch(url);
        const data = await res.json();
        if (data.success && Array.isArray(data.staff) && data.staff.length > 0) {
            allPocketStaff = data.staff;
            if(selectedPocketStaff) {
                const stillExists = allPocketStaff.find(s => s.emp_id == selectedPocketStaff.emp_id);
                if(!stillExists) clearStaffSelection();
            }
            const searchInp = document.getElementById('staffSearchInput');
            const q = (searchInp ? searchInp.value : '').trim();
            if(q) {
                filterStaffList();
            } else {
                renderStaffOptions(allPocketStaff);
            }
        } else {
            allPocketStaff = [];
            filteredPocketStaff = [];
            clearStaffSelection();
            if(listEl) {
                listEl.innerHTML = '';
                const emptyDiv = document.createElement('div');
                emptyDiv.className = 'staff-dd-empty';
                emptyDiv.innerText = data.message || 'No staff found for this branch';
                listEl.appendChild(emptyDiv);
            }
            if(branchLabel) branchLabel.innerText = fmtBranch(currentStaffBranch);
            const badge = document.getElementById('staffCountBadge');
            if(badge) badge.innerText = '0 employees';
        }
    } catch(e) {
        allPocketStaff = [];
        filteredPocketStaff = [];
        if(listEl) {
            listEl.innerHTML = '';
            const emptyDiv = document.createElement('div');
            emptyDiv.className = 'staff-dd-empty';
            emptyDiv.innerText = `Error loading staff (${e.message || 'connection'})`;
            listEl.appendChild(emptyDiv);
        }
    }
}
async function verifyAdmin() {
    const u = document.getElementById('adminUser').value.trim();
    const p = document.getElementById('adminPass').value;
    const err = document.getElementById('adminLoginErr');
    const btn = document.getElementById('loginBtn');
    if(!u || !p) {
        err.innerText = "Email and password required";
        err.style.display = "block";
        return;
    }
    err.style.display = "none";
    btn.disabled = true;
    btn.innerText = "Verifying...";
    try {
        const res = await fetch('/api/login', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ email: u, password: p })
        });
        const data = await res.json();
        btn.disabled = false;
        btn.innerText = "Login";
        const role = (data.user && data.user.role) ? data.user.role.toLowerCase() : '';
        const pocketRole = (data.user && data.user.pocketstore_role) ? data.user.pocketstore_role.toLowerCase() : role;
        const isAuthorized = data.success && (role.includes('admin') || role.includes('manager') || role === 'superadmin' || pocketRole.includes('admin') || pocketRole.includes('manager'));
        
        if(isAuthorized) {
            currentAdminSchool = (data.user && (data.user.branch || data.user.school_college)) ? (data.user.branch || data.user.school_college) : 'PocketStore';
            const adminName = (data.user && (data.user.name || data.user.username)) ? (data.user.name || data.user.username) : u;
            const sessionData = {
                username: u,
                name: adminName,
                role: role,
                pocketstore_role: pocketRole,
                school_college: currentAdminSchool,
                branch: currentAdminSchool,
                api_key: (data.user && data.user.api_key) || '',
                token: data.token || (data.user && data.user.token) || '',
                loginTime: Date.now()
            };
            try {
                localStorage.setItem('vibeid_kiosk_admin', JSON.stringify(sessionData));
            } catch(e) {}
            document.getElementById('adminLoginCard').style.display = 'none';
            document.getElementById('adminEnrollCard').style.display = 'block';
            document.getElementById('adminBadge').innerText = currentAdminSchool || 'PocketStore';
            loadGroups();
            loadPocketStoreStaff();
        } else {
            err.innerText = data.message || "Invalid PocketStore credentials";
            err.style.display = "block";
        }
    } catch(e) {
        btn.disabled = false;
        btn.innerText = "Login";
        err.innerText = "Connection error";
        err.style.display = "block";
    }
}
function startReg() {
    const nameVal = document.getElementById('name').value.trim();
    const err = document.getElementById('adminEnrollErr');
    if(!selectedPocketStaff || !nameVal) {
        if(err) { err.innerText = "Please select a PocketStore employee from the dropdown"; err.style.display = "block"; }
        return;
    }
    if(err) err.style.display = "none";
    closeAdmin();
    camSessionId++;
    clearScanTimer();
    kMode='register';
    isCam=true;
    proc=false;
    scanLocked=false;
    lastGuidanceMsg=''; lastGuidanceAt=0; notRegAttempts=0; spoofAttempts=0;
    resetCamUI();
    regAttempts=0;
    document.getElementById('cameraContainer').style.display='flex';
    stat.innerText = "Scanning...";
    const sess = camSessionId;
    startCam();
    setTimeout(()=>{ if(isCam && kMode==='register' && sess===camSessionId) action('register'); }, 2500);
}
async function action(type) {
    if(!isCam || proc || scanLocked) return;
    const sess = camSessionId;
    if(!video.videoWidth || !video.videoHeight) {
        if(type === 'register') {
            setTimeout(() => { if(isCam && kMode==='register' && sess===camSessionId) action('register'); }, 500);
        } else {
            scheduleNextScan(400);
        }
        return;
    }
    proc=true;
    stat.innerText = "Scanning...";
    const canvas=document.createElement('canvas');
    canvas.width=video.videoWidth;
    canvas.height=video.videoHeight;
    canvas.getContext('2d').drawImage(video,0,0);
    const imgData = canvas.toDataURL('image/jpeg', 0.85);
    if(!imgData || imgData === 'data:,' || imgData.length < 50) {
        proc = false;
        if(type === 'register') {
            setTimeout(() => { if(isCam && kMode==='register' && sess===camSessionId) action('register'); }, 500);
        } else {
            scheduleNextScan(400);
        }
        return;
    }
    try {
        const selectedGroup = document.getElementById('empGroup') ? document.getElementById('empGroup').value : 'Default';
        const storedDev = getActiveKioskDeviceId();
        let pEmpId = (type === 'register' && selectedPocketStaff) ? selectedPocketStaff.emp_id : null;
        let pEcnCode = (type === 'register' && selectedPocketStaff) ? (selectedPocketStaff.ecn_code || '') : '';
        let pDev = (type === 'register' && selectedPocketStaff && selectedPocketStaff.device_id) ? selectedPocketStaff.device_id : storedDev;
        let pBranch = (type === 'register' && selectedPocketStaff) ? selectedPocketStaff.branch : '';
        const res=await fetch('/process',{
            method:'POST',
            headers:{'Content-Type':'application/json'},
            body:JSON.stringify({
                type,
                name:document.getElementById('name').value,
                emp_id:pEmpId,
                ecn_code:pEcnCode,
                device_id:pDev,
                branch:pBranch,
                group_name:selectedGroup,
                mode,
                school_college:currentAdminSchool,
                image:imgData
            })
        });
        const data=await res.json();
        if(!isCam || sess !== camSessionId) {
            proc = false;
            return;
        }
        if(data.success || data.stop_scan) {
            // Lock scanning immediately so standing in front of camera while waiting for sound
            // never triggers "Scanning..." or "Already Scanned".
            scanLocked = true;
            notRegAttempts = 0;
            spoofAttempts = 0;
            clearScanTimer();
            stat.style.display = 'none';
            const ring = document.getElementById('faceGuideWrap');
            const badge = document.getElementById('scanResultBadge');
            if(ring) {
                ring.classList.remove('success', 'error');
                ring.classList.add(data.success ? 'success' : 'error');
            }
            if(badge) {
                if(data.success) {
                    badge.style.background = '#10b981';
                    badge.style.boxShadow = '0 4px 18px rgba(16,185,129,0.65)';
                    badge.innerHTML = CHECK_ICON_SVG;
                } else {
                    badge.style.background = '#f43f5e';
                    badge.style.boxShadow = '0 4px 18px rgba(244,63,94,0.65)';
                    badge.innerHTML = ALERT_ICON_SVG;
                }
            }
            const resCard = document.getElementById('scanResultCard');
            const nameEl = document.getElementById('scannedEmpName');
            const subEl = document.getElementById('scannedStatusText');
            if(nameEl) {
                let disp = data.name || (type === 'register' ? document.getElementById('name').value : 'Recognized');
                if(data.emp_id) disp += ` ID: ${data.emp_id}`;
                nameEl.innerText = disp;
            }
            if(subEl) {
                if(!data.success) {
                    subEl.innerText = data.status_label || data.message || 'Scan Notice';
                } else if(type === 'register') {
                    subEl.innerText = 'Face Registered Successfully';
                } else {
                    let statusLabel = 'Marked attendance';
                    if(mode === 'IN') statusLabel = 'Checked In Successfully';
                    else if(mode === 'OUT') statusLabel = 'Checked Out Successfully';
                    else if(mode === 'LUNCH_IN') statusLabel = 'Lunch Started';
                    else if(mode === 'LUNCH_OUT') statusLabel = 'Lunch Ended';
                    subEl.innerText = statusLabel;
                }
            }
            if(resCard) resCard.style.display = 'flex';
            proc = false;
            speakAndFinish(data.message, sess, () => {
                closeCam();
                if(type === 'register' && data.success && getKioskAdminSession()) {
                    setTimeout(openAdmin, 200);
                }
            });
            return;
        } else {
            let nextDelay = 1500;
            if(data.message === "Spoof Detected") {
                notRegAttempts = 0;
                spoofAttempts++;
                if(spoofAttempts < 2) {
                    // Wait for consecutive frame confirmation to avoid false spoof alerts on live faces
                    stat.innerText = "Scanning...";
                    nextDelay = 700;
                } else {
                    stat.innerText = "Spoof Detected";
                    const ring = document.getElementById('faceGuideWrap');
                    if(ring) {
                        ring.classList.add('error');
                        setTimeout(() => { if(ring) ring.classList.remove('error'); }, 1200);
                    }
                    if(data.voice && (data.speech || data.message)) {
                        speakGuidance(data.speech || data.message);
                    }
                }
            } else if(data.not_registered || data.message === "Not Registered") {
                spoofAttempts = 0;
                notRegAttempts++;
                const isBorderline = (typeof data.score === 'number' && data.score >= 0.38 && notRegAttempts < 2);
                if(isBorderline) {
                    stat.innerText = "Scanning...";
                } else {
                    stat.innerText = "Not Registered";
                    const ring = document.getElementById('faceGuideWrap');
                    if(ring) {
                        ring.classList.add('error');
                        setTimeout(() => { if(ring) ring.classList.remove('error'); }, 1200);
                    }
                    if(data.voice && (data.speech || data.message)) {
                        speakGuidance(data.speech || data.message);
                    }
                }
            } else {
                notRegAttempts = 0;
                spoofAttempts = 0;
                stat.innerText = "Scanning...";
            }
            stat.style.display = 'inline-block';
            if(data.voice && data.guidance && (data.speech || data.message)) {
                speakGuidance(data.speech || data.message);
            }
            proc = false;
            if(type === 'register') {
                setTimeout(() => { if(isCam && !scanLocked && kMode==='register' && sess===camSessionId) action('register'); }, data.message === "Spoof Detected" && spoofAttempts < 2 ? 1000 : 2000);
            } else {
                scheduleNextScan(nextDelay);
            }
            return;
        }
    } catch(e) {
        if(!isCam || sess !== camSessionId) {
            proc = false;
            return;
        }
        stat.innerText="Scanning...";
        stat.style.display = 'inline-block';
        proc = false;
        if(type === 'register') {
            setTimeout(() => { if(isCam && !scanLocked && kMode==='register' && sess===camSessionId) action('register'); }, 2000);
        } else {
            scheduleNextScan(1500);
        }
        return;
    }
}

// Progressive Web App (PWA) Logic
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js', { scope: '/' })
            .then(reg => {
                try { reg.update(); } catch(e) {}
                console.log('[PWA SW] Registered scope:', reg.scope);
            })
            .catch(err => console.warn('[PWA SW] Reg failed:', err));
    });
}
let deferredInstallPrompt = null;
const pwaBtn = document.getElementById('pwaInstallBtn');
const pwaText = document.getElementById('pwaInstallText');
const isAppStandalone = window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;

function checkPWAState() {
    if (isAppStandalone) {
        if (pwaBtn) pwaBtn.style.display = 'none';
        return;
    }
    if (pwaBtn) {
        pwaBtn.style.display = 'inline-flex';
    }
}

window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    checkPWAState();
});

window.addEventListener('appinstalled', () => {
    deferredInstallPrompt = null;
    if (pwaBtn && pwaText) {
        pwaText.innerText = 'Installed!';
        setTimeout(() => { pwaBtn.style.display = 'none'; }, 3000);
    }
});

function installPWA() {
    if (deferredInstallPrompt) {
        deferredInstallPrompt.prompt();
        deferredInstallPrompt.userChoice.then((choice) => {
            deferredInstallPrompt = null;
            checkPWAState();
        });
    } else {
        openPWAHelpModal();
    }
}

function openPWAHelpModal() {
    const m = document.getElementById('pwaHelpModal');
    if (m) m.style.display = 'flex';
}
function closePWAHelpModal() {
    const m = document.getElementById('pwaHelpModal');
    if (m) m.style.display = 'none';
}
checkPWAState();
</script></body></html>
"""

# defines the home page of this Flask Blueprint.
@bp.route('/')
def index():
    resp = make_response(render_template_string(TERMINAL_UI))
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


# Serves the PWA Web App Manifest
@bp.route('/manifest.webmanifest')
def serve_manifest():
    response = make_response(send_from_directory(STATIC_DIR, 'manifest.webmanifest', mimetype='application/manifest+json'))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response


# Serves the PWA Service Worker with root scope permissions
@bp.route('/sw.js')
def serve_service_worker():
    response = make_response(send_from_directory(STATIC_DIR, 'sw.js', mimetype='application/javascript'))
    response.headers['Service-Worker-Allowed'] = '/'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response


# endpoint that the frontend can call to retrieve attendance reports
@bp.route('/get_reports')
def get_reports():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'daily_reports')
    if perm_err:
        return perm_err

    date_q = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))

    # Company scoping: SuperAdmin can view all or filter; Company admin is strictly locked to their company!
    if auth["is_superadmin"]:
        req_comp = (request.args.get('school_college') or request.args.get('company') or '').strip()
        target_company = "" if req_comp.lower() in ["all", "all organizations", "all companies", "all companies (combined)", "none"] else req_comp
    else:
        target_company = auth["school_college"]

    emp_query = {}
    if target_company:
        emp_query["school_college"] = target_company

    employees = {}
    if registered_faces_col is not None:
        docs = list(registered_faces_col.find(emp_query))
        employees = {
            doc.get("name", "").strip(): {
                "reg_date": doc.get("registration_date", ""),
                "group_name": doc.get("group_name", "Default") or "Default",
                "is_active": doc.get("is_active", 1),
                "leave_date": doc.get("leave_date"),
                "school_college": doc.get("school_college", "") or "",
                "ecn_code": doc.get("ecn_code", "") or "",
                "emp_id": doc.get("emp_id")
            }
            for doc in docs if doc.get("name")
        }

    group_query = {"school_college": target_company} if target_company else {}
    all_groups = {g['group_name']: g for g in groups_col.find(group_query)} if groups_col is not None else {}
    names = list(employees.keys())
    data = attendance_col.find_one({"date": date_q}); raw_att = data.get("attendance", {}) if data else {}

    att = {}
    needs_db_cleanup = False
    #Detect and merge duplicate employee names
    for k, v in raw_att.items():
        name = k.strip()
        if k != name: needs_db_cleanup = True
        if name not in att: att[name] = v
        else:
            needs_db_cleanup = True
            #Merge attendance history
            att[name]['history'] = sorted(att[name].get('history', []) + v.get('history', []), key=lambda x: x['time'])
            #Merge the attendance timestamps
            for field in ['IN', 'LUNCH_IN', 'LUNCH_OUT', 'OUT']:
                if v.get(field):
                    if field == 'IN' or field == 'LUNCH_IN':
                        if not att[name].get(field) or v[field] < att[name][field]: att[name][field] = v[field]
                    else:
                        if not att[name].get(field) or v[field] > att[name][field]: att[name][field] = v[field]

    #Save cleaned data back to MongoDB
    if needs_db_cleanup:
        attendance_col.update_one({"date": date_q}, {"$set": {"attendance": att}})
    #Prepare the date and the output dictionary
    today_str = datetime.now().strftime('%Y-%m-%d')
    is_holiday_date = bool(holidays_col.find_one({"date": date_q})) if holidays_col is not None else False
    is_sunday_date = datetime.strptime(date_q, '%Y-%m-%d').weekday() == 6
    records = {}
    pending_att_updates = {}

    #it retrieves the registration date and assigned group.
    for name in names:
        name = name.strip()
        emp_data = employees.get(name, {})
        reg_date = emp_data.get('reg_date')
        emp_group = emp_data.get('group_name', 'Default')
        emp_att_key = str(emp_data.get('emp_id')).strip() if emp_data.get('emp_id') is not None else name
        emp_att_rec = att.get(emp_att_key) if emp_att_key in att else att.get(name)
        
        # Choose the correct group rules
        saved_rules = emp_att_rec.get("group_rules") if isinstance(emp_att_rec, dict) else None
        if date_q < today_str and saved_rules:
            if "_id" in saved_rules:
                saved_rules = {k: v for k, v in saved_rules.items() if k != "_id"}
            group_rules = saved_rules
        else:
            group_rules = all_groups.get(emp_group) or all_groups.get('Default')
            if group_rules and "_id" in group_rules:
                group_rules = {k: v for k, v in group_rules.items() if k != "_id"}
        
        # Determine whether the employee is active
        is_active = emp_data.get('is_active', 1)
        leave_date = emp_data.get('leave_date')
        include_inactive = request.args.get('include_inactive', 'false').lower() in ('1', 'true', 'yes')
        
        # Inactive employees should not be seen in reports unless explicitly requested
        if not is_active and not include_inactive:
            if not emp_att_rec:
                continue
            if leave_date and date_q > leave_date:
                continue

        #Handle employees who were not registered yet
        if reg_date and date_q < reg_date:
            records[name] = {
                "name": name, "status_type": "-", "IN": "-", "OUT": "-",
                "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                "history": [], "reason": "Not Registered",
                "shift_in": group_rules.get("shift_in", "09:00") if group_rules else "09:00",
                "group_rules": group_rules
            }
            continue

        # If employee is inactive and has no attendance today, skip unless include_inactive
        if not is_active and not emp_att_rec:
            if include_inactive:
                records[name] = {
                    "name": name, "status_type": "Disabled", "IN": "-", "OUT": "-",
                    "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                    "history": [], "reason": "Inactive Employee",
                    "shift_in": group_rules.get("shift_in", "09:00") if group_rules else "09:00",
                    "group_rules": group_rules
                }
            continue


        #Check whether the employee has an attendance record
        if emp_att_rec:
            records[name] = get_enhanced_record(name, date_q, emp_att_rec, group_rules=group_rules, is_holiday=is_holiday_date)
            
            # If the employee is inactive on this date, always override to Disabled
            if not is_active and leave_date and date_q >= leave_date:
                records[name]['status_type'] = 'Disabled'
                records[name]['IN'] = '-'
                records[name]['OUT'] = '-'
                records[name]['LUNCH_IN'] = '-'
                records[name]['LUNCH_OUT'] = '-'
                records[name]['total_work'] = '00:00:00'
                records[name]['total_work_live'] = '00:00:00'
                records[name]['time_short'] = ''
                
            #  Check whether the attendance record needs to be synchronized with DB
            needs_sync = (
                records[name]['total_work'] != emp_att_rec.get('total_work') or
                records[name]['status_type'] != emp_att_rec.get('status_type') or
                'group_rules' not in emp_att_rec or
                'shift_total' not in emp_att_rec or
                'time_short' not in emp_att_rec or
                'total_work_live' not in emp_att_rec
            )
            if needs_sync:
                pending_att_updates[f"attendance.{emp_att_key}"] = records[name]
        else: 
            if is_holiday_date: status = "Holiday"
            elif is_sunday_date: status = "Sunday"
            else: status = "Absent"

            #creates missing attendance records
            records[name] = {
                "name": name, "status_type": status, "history": [],
                "shift_in": group_rules.get("shift_in", "09:00") if group_rules else "09:00",
                "group_rules": group_rules
            }
            pending_att_updates[f"attendance.{emp_att_key}"] = records[name]

    if pending_att_updates:
        attendance_col.update_one({"date": date_q}, {"$set": pending_att_updates}, upsert=True)
    
    #handles cleanup of old or invalid attendance entries.
    if needs_db_cleanup:
        attendance_col.update_one({"date": date_q}, {"$set": {"attendance": att}})

    # Attach school_college, group_name, ecn_code, and employment status to each record for frontend filtering
    for name in records:
        emp_meta = employees.get(name, {})
        records[name]['school_college'] = emp_meta.get('school_college', '')
        records[name]['group_name'] = emp_meta.get('group_name', 'Default')
        records[name]['ecn_code'] = emp_meta.get('ecn_code', '')
        records[name]['is_active'] = emp_meta.get('is_active', 1)
        records[name]['leave_date'] = emp_meta.get('leave_date')

    if target_company:
        records = {k: v for k, v in records.items() if (v.get('school_college') or '').strip().lower() == target_company.lower()}

    return jsonify({"success": True, "company": target_company or "All Organizations", "records": records})

#retrieve an employee's attendance history for a specific date range.
@bp.route('/get_employee_history')
def get_employee_history():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employee_history')
    if perm_err:
        return perm_err

    name = request.args.get('name', '').strip()
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    #name is empty or contains only spaces, the API returns an error response instead of fetching attendance
    if not name: return jsonify({"success": False, "message": "Name required"}), 400
    
    #Fetch employee registration details from MongoDB (with SQLite fallback)
    req_emp_id = (request.args.get('emp_id') or '').strip()
    emp_doc = None
    emp_id_key = None
    if registered_faces_col is not None:
        if req_emp_id:
            emp_doc = registered_faces_col.find_one({"emp_id": int(req_emp_id) if req_emp_id.isdigit() else req_emp_id})
        else:
            emp_doc = registered_faces_col.find_one({"name": name.strip()})
    if emp_doc:
        reg_date = emp_doc.get("registration_date")
        emp_group = emp_doc.get("group_name", "Default") or "Default"
        is_active = emp_doc.get("is_active", 1)
        leave_date = emp_doc.get("leave_date")
        emp_company = (emp_doc.get("branch") or emp_doc.get("school_college") or "").strip()
        if emp_doc.get("emp_id") is not None:
            emp_id_key = str(emp_doc.get("emp_id")).strip()
    else:
        reg_date = None
        emp_group = 'Default'
        is_active = 1
        leave_date = None
        emp_company = ""

    # If caller is not SuperAdmin, enforce that employee belongs to their company
    if not auth["is_superadmin"]:
        caller_company = auth["school_college"].strip().lower()
        if emp_company and caller_company and emp_company.lower() != caller_company:
            return jsonify({
                "success": False,
                "error": "Forbidden",
                "message": f"Access denied. Employee '{name}' belongs to '{emp_company}', not '{auth['school_college']}'."
            }), 403

    # Generate all dates in the range
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    delta = end_dt - start_dt
    
    all_dates = [(start_dt + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(delta.days + 1)]
    all_dates.sort(reverse=True)
    
    # Fetch existing docs & holidays once from DB
    existing_docs = {d['date']: d for d in attendance_col.find({"date": {"$gte": start_date, "$lte": end_date}})}
    holidays_set = {h['date'] for h in holidays_col.find({"date": {"$gte": start_date, "$lte": end_date}})} if holidays_col is not None else set()

    #Get today's date and the employee's group rules
    today_str = datetime.now().strftime('%Y-%m-%d')
    live_group_rules = groups_col.find_one({"group_name": emp_group}) or groups_col.find_one({"group_name": "Default"})
    if live_group_rules and "_id" in live_group_rules:
        live_group_rules = {k: v for k, v in live_group_rules.items() if k != "_id"}
    
    #Process every date in the history
    history = []
    for date_str in all_dates:
        doc = existing_docs.get(date_str)
        att_data = None
        if doc:
            day_att = doc.get('attendance', {}) or {}
            att_data = (day_att.get(emp_id_key) if emp_id_key else None) or day_att.get(name) or day_att.get(name + " ")
        
        #Select the correct group rules for each date
        date_rules = None
        if date_str < today_str and att_data and "group_rules" in att_data:
            date_rules = att_data.get("group_rules")
            if date_rules and "_id" in date_rules:
                date_rules = {k: v for k, v in date_rules.items() if k != "_id"}
        
        if not date_rules:
            date_rules = live_group_rules

        # Handle employees who were not registered yet
        if reg_date and date_str < reg_date:
            history.append({
                "date": date_str, "IN": "-", "OUT": "-", "LUNCH_IN": "-", "LUNCH_OUT": "-", 
                "status_type": "Not Registered", "total_work": "00:00:00", "reason": "",
                "shift_in": date_rules.get("shift_in", "09:00") if date_rules else "09:00",
                "group_rules": date_rules
            })
            continue

        #Handle employees who have left the company
        if not is_active and leave_date and date_str >= leave_date:
            history.append({
                "date": date_str, "IN": "-", "OUT": "-", "LUNCH_IN": "-", "LUNCH_OUT": "-", 
                "status_type": "Disabled", "total_work": "00:00:00", "reason": "No longer with company",
                "shift_in": date_rules.get("shift_in", "09:00") if date_rules else "09:00",
                "group_rules": date_rules
            })
            continue  #prevents the normal attendance calculation from running for that date.

        is_holiday = date_str in holidays_set
        #If attendance exists, enhance the record
        if att_data:
            enhanced = get_enhanced_record(name, date_str, att_data, group_rules=date_rules, is_holiday=is_holiday)

        #If attendance does not exist, determine the status
        else:
            dt = datetime.strptime(date_str, '%Y-%m-%d')
            is_sunday = dt.weekday() == 6
            
            if is_holiday: status = "Holiday"
            elif is_sunday: status = "Sunday"
            else: status = "Absent"
            
            # Return a complete structure for consistency
            enhanced = {
                "IN": "-", "OUT": "-", "LUNCH_IN": "-", "LUNCH_OUT": "-", 
                "status_type": status, "total_work": "00:00:00", "reason": "",
                "shift_in": date_rules.get("shift_in", "09:00") if date_rules else "09:00",
                "group_rules": date_rules
            }
    
        #Add the date and append the record
        enhanced['date'] = date_str
        history.append(enhanced)
            
    return jsonify({
        "success": True, 
        "history": history,
        "is_active": is_active,
        "leave_date": leave_date,
        "group_name": emp_group,
        "reg_date": reg_date
    })

def _has_mode_today(rec, target_mode):
    """Return True if an employee attendance record already contains target_mode for the day."""
    if not isinstance(rec, dict):
        return False
    mode_key = str(target_mode or "").strip().upper()
    val = str(rec.get(mode_key) or "").strip()
    if val and val not in ("-", "--:--", "--:--:--", "None", "null"):
        return True
    for ev in (rec.get("history") or []):
        if isinstance(ev, dict) and str(ev.get("mode") or "").strip().upper() == mode_key:
            return True
    return False


def _get_today_attendance_record(day_data, emp_name):
    """Find an employee's attendance entry in day_data, tolerating trailing spaces or case differences."""
    att = day_data.get("attendance", {}) if isinstance(day_data, dict) else {}
    if not isinstance(att, dict):
        return {}
    if emp_name in att and isinstance(att[emp_name], dict):
        return att[emp_name]
    emp_lower = emp_name.strip().lower()
    for k, v in att.items():
        if isinstance(k, str) and k.strip().lower() == emp_lower and isinstance(v, dict):
            return v
    return {}


def _has_mode_csv_today(emp_name, today_str, target_mode):
    """Offline fallback check against LOG_FILE when PostgreSQL is unavailable."""
    if not os.path.exists(LOG_FILE):
        return False
    emp_lower = emp_name.strip().lower()
    mode_upper = str(target_mode or "").strip().upper()
    try:
        with open(LOG_FILE, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = [p.strip() for p in line.strip().split(',')]
                if len(parts) >= 4 and parts[0] == today_str and parts[2].lower() == emp_lower and parts[3].upper() == mode_upper:
                    return True
    except Exception:
        pass
    return False


def _is_spoof_detected(frame, face, img_w, img_h):
    """Run MiniFASNetV2 (2.7x) & MiniFASNetV1SE (4.0x) on a centered square-padded face crop."""
    if not (ai.spoof_v2 and ai.spoof_v1):
        return False
    try:
        x1, y1, x2, y2 = map(int, face.bbox)
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w // 2, y1 + h // 2
        def get_p(model, scale):
            side = max(1, int(max(w, h) * (scale / 2.0)))
            tx1, ty1, tx2, ty2 = cx - side, cy - side, cx + side, cy + side
            pl = max(0, -tx1); pt = max(0, -ty1)
            pr = max(0, tx2 - img_w); pb = max(0, ty2 - img_h)
            sub = frame[max(0, ty1):min(img_h, ty2), max(0, tx1):min(img_w, tx2)]
            crop = cv2.copyMakeBorder(sub, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else sub
            blob = cv2.resize(crop, (80, 80)).astype(np.float32)
            blob = np.expand_dims(blob.transpose(2, 0, 1), axis=0)
            out = model.run(None, {ai.spoof_input_name: blob})[0]
            exp = np.exp(out[0] - np.max(out[0]))
            return exp / exp.sum()
        p27, p40 = get_p(ai.spoof_v2, 2.7), get_p(ai.spoof_v1, 4.0)
        combined = p27 + p40
        pred_label = int(np.argmax(combined))
        avg_live = float((p27[1] + p40[1]) / 2.0)
        print(f"🔍 [LIVENESS] 2.7x: {p27[1]:.4f} | 4.0x: {p40[1]:.4f} | avg: {avg_live:.4f} | label: {pred_label}")
        if pred_label != 1 or avg_live < 0.40:
            print(f"❌ [SPOOF REJECTED] Low scores: {p27[1]:.4f}, {p40[1]:.4f} (avg={avg_live:.4f}, label={pred_label})")
            return True
    except Exception as se:
        print(f"[WARN] Liveness check skipped: {se}")
    return False


def _normalize_branch(branch_raw):
    """Normalize branch identifiers consistently while rejecting empty/wildcard placeholders."""
    s = " ".join(str(branch_raw or "").strip().lower().split())
    if not s or s in ("default", "all", "all organizations", "all companies", "pocketstore", "none", "null"):
        return ""
    m = re.match(r'^branch\s*(\d+)$', s)
    if m:
        return f"branch {int(m.group(1))}"
    if s.isdigit():
        return f"branch {int(s)}"
    return s


def _load_env_device_branches():
    """Load trusted device_id -> branch mappings from server environment variables."""
    mapping = {}
    raw_map = (os.getenv("DEVICE_BRANCHES") or "").strip()
    if raw_map:
        if raw_map.startswith("{"):
            try:
                parsed = json.loads(raw_map)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        dk = str(k or "").strip().lower()
                        bv = str(v or "").strip()
                        if dk and bv:
                            mapping[dk] = bv
            except Exception:
                pass
        else:
            for item in raw_map.split(","):
                sep = "=" if "=" in item else (":" if ":" in item else None)
                if sep:
                    k, v = item.split(sep, 1)
                    dk = k.strip().lower()
                    bv = v.strip()
                    if dk and bv:
                        mapping[dk] = bv
    env_dev = (os.getenv("POCKETSTORE_DEVICE_ID") or "").strip().lower()
    env_br = (os.getenv("POCKETSTORE_DEVICE_BRANCH") or "").strip()
    if env_dev and env_br and env_dev not in mapping:
        mapping[env_dev] = env_br
    return mapping


def _get_trusted_device_branch(device_id):
    """Retrieve the trusted server-registered branch for scanner device_id (never trusts client request branch)."""
    dev = str(device_id or "").strip()
    if not dev:
        return ""
    db_branch = get_device_branch(dev)
    if db_branch:
        return str(db_branch).strip()
    env_map = _load_env_device_branches()
    return str(env_map.get(dev.lower()) or "").strip()


def _resolve_unique_employee_by_id(emp_id_raw, ecn_code_raw=None):
    """
    Strictly resolve a unique, active employee record by external `ecn_code` (API `id`),
    falling back to unique `emp_id` only when `ecn_code` is not available (never by name).
    Returns (doc_dict, error_code, error_message).
    """
    ecn_str = str(ecn_code_raw or "").strip()
    emp_str = str(emp_id_raw or "").strip()
    if not ecn_str and not emp_str:
        return None, "INVALID_EMPLOYEE_IDENTITY", "Employee identity could not be verified (missing ecn_code/emp_id)."

    if registered_faces_col is not None:
        if ecn_str:
            doc = registered_faces_col.find_one({"ecn_code": ecn_str})
            if not doc:
                return None, "EMPLOYEE_NOT_FOUND", f"No employee record found for ecn_code '{ecn_str}'."
            raw_act = doc.get("is_active")
            active_int = 1 if raw_act is None else int(raw_act)
            if active_int != 1:
                return None, "INACTIVE_EMPLOYEE", "Employee is deleted or inactive. Face recognition is not allowed."
            return doc, None, None

        if hasattr(registered_faces_col, "find_all_by_emp_id"):
            matches = registered_faces_col.find_all_by_emp_id(emp_str)
        else:
            query_val = int(emp_str) if emp_str.isdigit() else emp_str
            doc = registered_faces_col.find_one({"emp_id": query_val})
            matches = [doc] if doc else []
        if len(matches) == 0:
            return None, "EMPLOYEE_NOT_FOUND", f"No employee record found for emp_id '{emp_str}'."
        if len(matches) > 1:
            emb_matches = [m for m in matches if m.get("avg_embedding") is not None]
            if len(emb_matches) == 1:
                matches = emb_matches
            else:
                return None, "AMBIGUOUS_EMPLOYEE_IDENTITY", f"Ambiguous employee identity for emp_id '{emp_str}'."
        emp_doc = matches[0]
        raw_act = emp_doc.get("is_active")
        active_int = 1 if raw_act is None else int(raw_act)
        if active_int != 1:
            return None, "INACTIVE_EMPLOYEE", "Employee is deleted or inactive. Face recognition is not allowed."
        return emp_doc, None, None

    return None, "EMPLOYEE_NOT_FOUND", f"No employee record found for '{ecn_str or emp_str}'."


#It accepts an image from a mobile or web scanner, detects a face, checks whether it is a real face
@bp.route('/process', methods=['POST'])          # Receive the image and request data
def process():
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"success": False, "message": "Invalid JSON body"}), 400
        action_type = data.get('type')
        raw_img = data.get('image', '')
        if not raw_img or ',' not in raw_img:
            return jsonify({"success": False, "message": "No image data received"}), 400
        try:
            img_bytes = base64.b64decode(raw_img.split(',')[1])
            if not img_bytes:
                return jsonify({"success": False, "message": "Empty image data"}), 400
            frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return jsonify({"success": False, "message": "Could not decode camera image"}), 400
        except Exception as img_err:
            return jsonify({"success": False, "message": f"Image decoding error: {img_err}"}), 400

        faces = ai.face_app.get(frame)
        if not faces:
            return jsonify({"success": False, "message": "No Face Found"}), 200
        face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0]    #select largest face

        # Ignore weak/blurry non-face detections (e.g., when moving phone in another direction)
        if float(getattr(face, 'det_score', 1.0) or 1.0) < 0.55:
            return jsonify({"success": False, "message": "No Face Found"}), 200

        # Check face distance using bounding box size relative to camera frame
        img_h, img_w = frame.shape[:2]
        fx1, fy1, fx2, fy2 = map(float, face.bbox)
        fw, fh = max(0.0, fx2 - fx1), max(0.0, fy2 - fy1)
        min_dim = float(max(1, min(img_w, img_h)))
        face_ratio = max(fw, fh) / min_dim
        touches_edge = (fx1 <= 4 or fy1 <= 4 or fx2 >= img_w - 4 or fy2 >= img_h - 4)

        if face_ratio < 0.22:
            return jsonify({
                "success": False,
                "voice": True,
                "guidance": "COME_CLOSER",
                "message": "Too far, please come closer."
            })
        if face_ratio > 0.74 or (touches_edge and face_ratio > 0.58):
            return jsonify({
                "success": False,
                "voice": True,
                "guidance": "MOVE_BACK",
                "message": "Too close, please move back."
            })

        # Check liveness/anti-spoofing for any detected face (registered, unregistered, or during enrollment)
        if _is_spoof_detected(frame, face, img_w, img_h):
            _audit(
                "SPOOF_DETECTED",
                "Face Scan Rejected (Spoof)",
                status="REJECTED",
                category="SECURITY",
                device_id=(data.get("device_id") or request.headers.get("X-Device-ID") or "").strip(),
                message="Spoof detected during camera scan.",
                details={"action_type": action_type}
            )
            return jsonify({
                "success": False,
                "voice": True,
                "spoof": True,
                "message": "Spoof Detected",
                "speech": "Spoof detected. Please use a live face."
            })

        # register face in the database
        if action_type == 'register':
            name = data.get('name', '').strip()
            if not name:
                return jsonify({"success": False, "message": "Please enter employee name before registering"}), 400
            school_college = data.get('school_college', '').strip()
            group_name = data.get('group_name', '').strip() or 'Default'
            today_date = datetime.now().strftime('%Y-%m-%d')

            ext_id_raw = data.get('ecn_code') or data.get('external_id') or data.get('staff_id') or data.get('id')
            ext_id_str = str(ext_id_raw).strip() if ext_id_raw is not None else ""
            emp_id_raw = data.get('emp_id')
            emp_id_str = str(emp_id_raw).strip() if emp_id_raw is not None else ""
            if not emp_id_str and not ext_id_str:
                return jsonify({"success": False, "message": "Unique Employee ID (emp_id or ecn_code) is required for face registration."}), 400
            if not emp_id_str:
                emp_id_str = ext_id_str
            emp_id_db = int(emp_id_str) if emp_id_str.lstrip("-").isdigit() else None

            device_id_val = (data.get('device_id') or '').strip() or 'DEVICE-01'
            branch_val = (data.get('branch') or school_college or '').strip()

            # Step 1-6 of Face Registration Integration:
            # Sync external Staff API -> Prisma ORM, verify is_active == 1, and obtain/create DB record
            reg_prep = prepare_staff_for_registration(external_id=ext_id_str, emp_id=emp_id_str)
            if not reg_prep.get("allowed"):
                _audit(
                    "EMPLOYEE_REGISTER_BLOCKED",
                    f"Blocked face registration for {ext_id_str or emp_id_str}",
                    status="REJECTED",
                    category="EMPLOYEE",
                    emp_id=emp_id_str,
                    emp_name=name,
                    branch=branch_val,
                    device_id=device_id_val,
                    message=reg_prep.get("message", "Employee is inactive or unavailable for registration.")
                )
                return jsonify({
                    "success": False,
                    "message": reg_prep.get("message", "Employee is inactive / deleted and cannot register.")
                }), reg_prep.get("http_status", 403)

            synced_emp = reg_prep.get("employee")
            emp_doc = synced_emp
            if emp_doc is None and registered_faces_col is not None:
                try:
                    if ext_id_str:
                        emp_doc = registered_faces_col.find_one({"ecn_code": ext_id_str})
                    if emp_doc is None and emp_id_db is not None:
                        emp_doc = registered_faces_col.find_one({"emp_id": emp_id_db})
                except Exception:
                    emp_doc = None

            if emp_doc:
                name = str(emp_doc.get("name") or name).strip()
                branch_val = str(branch_val or emp_doc.get("branch") or emp_doc.get("school_college") or "").strip()
                if emp_doc.get("emp_id") is not None:
                    emp_id_db = emp_doc.get("emp_id")
                    emp_id_str = str(emp_id_db)

            if not _normalize_branch(branch_val):
                return jsonify({"success": False, "message": "Assigned employee branch is required for registration."}), 400

            if emp_doc and emp_doc.get("group_name"):
                emp_group = emp_doc.get("group_name")
            else:
                emp_group = group_name

            emp_ecn = str((emp_doc.get("ecn_code") if emp_doc else "") or ext_id_str or emp_id_str).strip()
            db_emp_pk = emp_doc.get("id") if emp_doc and emp_doc.get("id") is not None else None

            saved_doc = {
                "name": name,
                "avg_embedding": pickle.dumps(face.normed_embedding),
                "registration_date": str((emp_doc.get("registration_date") if emp_doc else "") or today_date),
                "school_college": branch_val,
                "group_name": emp_group,
                "ecn_code": emp_ecn,
                "is_active": 1,
                "leave_date": emp_doc.get("leave_date") if emp_doc else None,
                "emp_id": emp_id_db,
                "device_id": device_id_val,
                "branch": branch_val
            }
            if registered_faces_col is not None:
                try:
                    if db_emp_pk is not None:
                        upd_filter = {"id": int(db_emp_pk)}
                    elif emp_ecn:
                        upd_filter = {"ecn_code": emp_ecn}
                    elif emp_id_db is not None:
                        upd_filter = {"emp_id": emp_id_db}
                    else:
                        upd_filter = {"name": name}
                    registered_faces_col.update_one(upd_filter, {"$set": saved_doc}, upsert=True)
                    updated_row = registered_faces_col.find_one(upd_filter)
                    if updated_row and updated_row.get("id") is not None:
                        db_emp_pk = updated_row.get("id")
                except Exception as pg_err:
                    print(f"[PostgreSQL] Save error: {pg_err}")
                    return jsonify({"success": False, "message": f"Database error saving registration: {pg_err}"}), 500
            else:
                return jsonify({"success": False, "message": "PostgreSQL database is not initialized."}), 500

            ai.reload_brain()
            _audit(
                "FACE_REGISTER",
                f"Registered face for {name}",
                status="SUCCESS",
                category="EMPLOYEE",
                emp_id=emp_id_str,
                emp_name=name,
                branch=branch_val,
                device_id=device_id_val,
                message=f"Face registered into group {emp_group}",
                details={"db_id": db_emp_pk, "group_name": emp_group, "ecn_code": emp_ecn}
            )
            return jsonify({
                "success": True, 
                "message": f"Registered {name}", 
                "id": db_emp_pk,
                "name": name,
                "emp_id": emp_id_str,
                "branch": branch_val,
                "group_name": emp_group, 
                "ecn_code": emp_ecn,
                "voice": True
            })
        
        # Check whether registered faces exist (ensure lazy load under WSGI)
        ai.ensure_brain_loaded()
        if ai.state["known_embeddings"] is None or len(ai.state["known_embeddings"]) == 0:
            ai.reload_brain()
        if ai.state["known_embeddings"] is None or len(ai.state["known_embeddings"]) == 0:
            return jsonify({
                "success": False,
                "not_registered": True,
                "message": "Not Registered",
                "voice": True,
                "speech": "You are not registered."
            })

        probe_emb = np.asarray(face.normed_embedding, dtype=np.float32).reshape(-1)
        probe_norm = float(np.linalg.norm(probe_emb))
        if probe_norm > 0:
            probe_emb = probe_emb / probe_norm
        scores = np.dot(ai.state["known_embeddings"], probe_emb)    #Match the scanned face with registered faces
        best = int(np.argmax(scores))
        best_score = float(scores[best])
        known_emp_ids_dbg = ai.state.get("known_emp_ids") or []
        best_emp_dbg = known_emp_ids_dbg[best] if best < len(known_emp_ids_dbg) else ""
        print(f"[FACE MATCH] best={ai.state['known_names'][best]} (emp_id={best_emp_dbg}) | score={best_score:.4f} | threshold={RECOGNITION_THRESHOLD} | total_known={len(ai.state['known_names'])}")
        
        # Check if the best match is above the threshold
        if best_score > RECOGNITION_THRESHOLD:
            match = ai.state["known_names"][best].strip()
            known_emp_ids = ai.state.get("known_emp_ids") or []
            known_ecn_codes = ai.state.get("known_ecn_codes") or []
            matched_emp_id = str(known_emp_ids[best]).strip() if best < len(known_emp_ids) and known_emp_ids[best] is not None else ""
            matched_ecn_code = str(known_ecn_codes[best]).strip() if best < len(known_ecn_codes) and known_ecn_codes[best] is not None else ""
            mode = (data.get('mode') or 'IN').strip().upper()
            today = datetime.now().strftime('%Y-%m-%d')
            t_str = datetime.now().strftime('%H:%M:%S')

            def _scan_notice(code, status_label, message, emp_id_val_out="", emp_name_out=match, http_status=200, branch_val="", device_val="", extra_details=None):
                det = {"mode": mode, "code": code}
                if extra_details:
                    det.update(extra_details)
                _audit(
                    code,
                    f"Scan Blocked: {status_label}",
                    status="REJECTED",
                    category="ATTENDANCE",
                    emp_id=emp_id_val_out,
                    emp_name=emp_name_out,
                    branch=branch_val,
                    device_id=device_val,
                    message=message,
                    details=det
                )
                return jsonify({
                    "success": False,
                    "stop_scan": True,
                    "code": code,
                    "name": emp_name_out,
                    "emp_id": emp_id_val_out,
                    "mode": mode,
                    "status_label": status_label,
                    "message": message,
                    "voice": True
                }), http_status

            # Step 3 & 4: Resolve local employee by external identifier `ecn_code` (never guess by name)
            emp_match_doc, id_err_code, id_err_msg = _resolve_unique_employee_by_id(matched_emp_id, ecn_code_raw=matched_ecn_code)
            if not emp_match_doc:
                if id_err_code == "INACTIVE_EMPLOYEE":
                    try:
                        ai.reload_brain()
                    except Exception:
                        pass
                    return _scan_notice(
                        "EMPLOYEE_DELETED_OR_INACTIVE",
                        "Face Recognition Blocked",
                        "Employee is deleted or inactive. Face recognition is not allowed.",
                        emp_id_val_out=matched_emp_id or matched_ecn_code,
                        emp_name_out=match,
                        http_status=403
                    )
                return _scan_notice(id_err_code or "INVALID_EMPLOYEE_IDENTITY", "Invalid Employee Identity", id_err_msg or "Employee identity could not be verified.", emp_id_val_out=matched_emp_id or matched_ecn_code, http_status=403)

            match = str(emp_match_doc.get("name") or match).strip()
            emp_group = emp_match_doc.get("group_name", "Default") or "Default"
            emp_id_display = str(emp_match_doc.get("emp_id") if emp_match_doc.get("emp_id") is not None else matched_emp_id).strip()
            emp_ecn_code = str(emp_match_doc.get("ecn_code") or matched_ecn_code or emp_id_display).strip()

            # Real-time fail-closed Staff API status check:
            # is_delete=true -> update local is_active=0 and block; API unreachable -> fail closed (503)
            rt_check = verify_employee_realtime_status(ecn_code=emp_ecn_code, emp_id=emp_id_display)
            if not rt_check.get("allowed"):
                return _scan_notice(
                    rt_check.get("code", "STAFF_VERIFICATION_FAILED"),
                    "Face Recognition Blocked",
                    rt_check.get("message", "Employee is deleted or inactive. Face recognition is not allowed."),
                    emp_id_val_out=emp_id_display,
                    emp_name_out=match,
                    http_status=rt_check.get("http_status", 403),
                    extra_details={"ecn_code": emp_ecn_code}
                )
            if rt_check.get("employee"):
                emp_match_doc = rt_check["employee"]
                match = str(emp_match_doc.get("name") or match).strip()

            # Step 5: Retrieve employee's assigned branch from the verified employee record
            emp_branch_raw = (emp_match_doc.get("branch") or emp_match_doc.get("school_college") or "").strip()
            emp_branch_norm = _normalize_branch(emp_branch_raw)
            if not emp_branch_norm:
                return _scan_notice("MISSING_EMPLOYEE_BRANCH", "Branch Not Assigned", f"{match}, your assigned branch is missing. Contact admin.", emp_id_val_out=emp_id_display, emp_name_out=match, http_status=403)

            # Step 6: Identify scanner/device's trusted registered branch and verify unique IMEI if provided
            explicit_device_id = (data.get("device_id") or request.headers.get("X-Device-ID") or "").strip()
            scanner_imei = normalize_imei(data.get("imei") or request.headers.get("X-Device-IMEI") or "")
            scanner_device_id = explicit_device_id or ("" if scanner_imei else (os.getenv("POCKETSTORE_DEVICE_ID") or "").strip())
            dev_identity = resolve_device_identity(device_id=scanner_device_id, imei=scanner_imei, include_inactive=True)
            if dev_identity:
                if int(dev_identity.get("is_active", 1)) != 1:
                    return _scan_notice(
                        "DEVICE_INACTIVE",
                        "Device Disabled",
                        f"Scanner device '{dev_identity.get('device_id') or scanner_device_id}' is inactive.",
                        emp_id_val_out=emp_id_display,
                        emp_name_out=match,
                        http_status=403,
                        branch_val=dev_identity.get("branch") or emp_branch_raw,
                        device_val=dev_identity.get("device_id") or scanner_device_id,
                        extra_details={"imei": scanner_imei or dev_identity.get("imei", "")}
                    )
                reg_imei = normalize_imei(dev_identity.get("imei"))
                if scanner_imei and reg_imei and scanner_imei.upper() != reg_imei.upper():
                    return _scan_notice(
                        "DEVICE_IMEI_MISMATCH",
                        "Device IMEI Mismatch",
                        f"Scanner IMEI '{scanner_imei}' does not match registered identity for device '{dev_identity.get('device_id')}'.",
                        emp_id_val_out=emp_id_display,
                        emp_name_out=match,
                        http_status=403,
                        branch_val=dev_identity.get("branch") or emp_branch_raw,
                        device_val=dev_identity.get("device_id") or scanner_device_id,
                        extra_details={"provided_imei": scanner_imei, "registered_imei": reg_imei}
                    )
                if not scanner_device_id:
                    scanner_device_id = str(dev_identity.get("device_id") or "").strip()

            scanner_branch_raw = _get_trusted_device_branch(scanner_device_id)
            scanner_branch_norm = _normalize_branch(scanner_branch_raw)
            if not scanner_device_id or not scanner_branch_norm:
                return _scan_notice("DEVICE_NOT_REGISTERED", "Device Not Authorized", f"Scanner device '{scanner_device_id or scanner_imei or 'UNKNOWN'}' is not registered to any branch.", emp_id_val_out=emp_id_display, emp_name_out=match, http_status=403, branch_val=emp_branch_raw, device_val=scanner_device_id, extra_details={"imei": scanner_imei} if scanner_imei else None)

            # Step 7 & 8: Enforce strict branch match across all modes (IN, LUNCH_IN, LUNCH_OUT, OUT)
            if emp_branch_norm != scanner_branch_norm:
                return _scan_notice(
                    "BRANCH_MISMATCH",
                    "Unauthorized Branch",
                    f"{match}, you are not authorized to punch at {scanner_branch_raw}. Your assigned branch is {emp_branch_raw}.",
                    emp_id_val_out=emp_id_display,
                    emp_name_out=match,
                    http_status=403,
                    branch_val=scanner_branch_raw,
                    device_val=scanner_device_id,
                    extra_details={"employee_branch": emp_branch_raw, "scanner_branch": scanner_branch_raw}
                )

            att_key = emp_id_display

            # Check existing attendance for today strictly by unique emp_id
            existing_day_data = {}
            if attendance_col is not None:
                try:
                    existing_day_data = attendance_col.find_one({"date": today}) or {}
                except Exception:
                    existing_day_data = {}
            existing_rec = _get_today_attendance_record(existing_day_data, att_key)
            has_mode = {
                m: _has_mode_today(existing_rec, m)
                for m in ('IN', 'LUNCH_IN', 'LUNCH_OUT', 'OUT')
            }

            # Prerequisite sequence rules: Check-In before Lunch/Out, and no Lunch/Out after Check-Out
            if mode in ('OUT', 'LUNCH_IN', 'LUNCH_OUT') and not has_mode['IN']:
                return _scan_notice("CHECK_IN_FIRST", "Please Check In First", f"{match}, please check in first.", emp_id_val_out=emp_id_display, branch_val=scanner_branch_raw, device_val=scanner_device_id)

            if has_mode['OUT'] and mode in ('OUT', 'LUNCH_IN', 'LUNCH_OUT'):
                return _scan_notice("ALREADY_CHECKED_OUT", "Already Checked Out Today", f"{match}, you have already checked out today.", emp_id_val_out=emp_id_display, branch_val=scanner_branch_raw, device_val=scanner_device_id)

            if mode == 'LUNCH_OUT' and not has_mode['LUNCH_IN']:
                return _scan_notice("LUNCH_IN_FIRST", "Please Lunch In First", f"{match}, please lunch in first.", emp_id_val_out=emp_id_display, branch_val=scanner_branch_raw, device_val=scanner_device_id)

            # Once-per-day rule for every attendance process (IN, LUNCH_IN, LUNCH_OUT, OUT)
            already_done_rules = {
                'IN':        ("ALREADY_CHECKED_IN",  "Already Checked In Today",  f"{match}, you have already checked in today."),
                'LUNCH_IN':  ("ALREADY_LUNCH_IN",    "Already Lunch In Today",    f"{match}, you have already done lunch in today."),
                'LUNCH_OUT': ("ALREADY_LUNCH_OUT",   "Already Lunch Out Today",   f"{match}, you have already done lunch out today."),
                'OUT':       ("ALREADY_CHECKED_OUT", "Already Checked Out Today", f"{match}, you have already checked out today."),
            }
            if mode in already_done_rules and has_mode.get(mode):
                code, status_label, msg = already_done_rules[mode]
                return _scan_notice(code, status_label, msg, emp_id_val_out=emp_id_display, branch_val=scanner_branch_raw, device_val=scanner_device_id)

            now = time.time()
            punch_key = f"{att_key}:{mode}"
            if now - ai.state["last_punch_timestamps"].get(punch_key, 0) < 10:
                _audit(
                    "PUNCH_COOLDOWN",
                    f"Ignored duplicate {mode} scan within 10s",
                    status="REJECTED",
                    category="ATTENDANCE",
                    emp_id=emp_id_display,
                    emp_name=match,
                    branch=scanner_branch_raw,
                    device_id=scanner_device_id,
                    message="Already Scanned (10s cooldown)",
                    details={"mode": mode}
                )
                return jsonify({"success": False, "message": "Already Scanned"})   #Prevent duplicate attendance scans
            ai.state["last_punch_timestamps"][punch_key] = now

            if attendance_col is not None:
                try:
                    upd = {"$set": {f"attendance.{att_key}.name": match, f"attendance.{att_key}.emp_id": emp_id_display}, "$push": {f"attendance.{att_key}.history": {"time": t_str, "mode": mode}}}
                    attendance_col.update_one({"date": today}, upd, upsert=True)
                except Exception: pass

            day_data = {}
            if attendance_col is not None:
                try:
                    day_data = attendance_col.find_one({"date": today}) or {}
                except Exception: day_data = {}
            rec = (day_data.get("attendance", {}) if isinstance(day_data, dict) else {}).get(att_key, {})

            # group can determine the shift start time, required working duration, and other attendance rules
            saved_rules = rec.get("group_rules") if isinstance(rec, dict) else None
            if saved_rules and isinstance(saved_rules, dict):
                group_rules = {k: v for k, v in saved_rules.items() if k != "_id"}
            else:
                try:
                    group_rules = resolve_group_rules(emp_group)
                except Exception:
                    group_rules = {}

            # Calculate actual working duration
            history_list = rec.get('history', []) if isinstance(rec, dict) else []
            w, s, m, parsed, shift_total_sec, time_short_sec = calculate_work_duration(history_list, rec or {}, today, return_parsed_times=True, group_rules=group_rules)
            total_work_str = f"{w//3600:02d}:{(w%3600)//60:02d}:{w%60:02d}"    #Convert work seconds into HH:MM:SS

            # Sync the full computed record back to DB so DB always matches the UI
            if attendance_col is not None:
                try:
                    sync_upd = {
                        f"attendance.{att_key}.IN":           parsed.get('IN'),
                        f"attendance.{att_key}.OUT":          parsed.get('OUT'),
                        f"attendance.{att_key}.LUNCH_IN":     parsed.get('LUNCH_IN'),
                        f"attendance.{att_key}.LUNCH_OUT":    parsed.get('LUNCH_OUT'),
                        f"attendance.{att_key}.total_work":      total_work_str,
                        f"attendance.{att_key}.total_work_live": total_work_str,
                        f"attendance.{att_key}.status_type":  s,
                        f"attendance.{att_key}.missing_info": m,
                        f"attendance.{att_key}.shift_total":  format_sec(shift_total_sec),
                        f"attendance.{att_key}.time_short":   format_sec(time_short_sec) if time_short_sec > 0 else "",
                        f"attendance.{att_key}.group_rules":  group_rules,
                        f"attendance.{att_key}.shift_in":     group_rules.get("shift_in", "09:00") if group_rules else "09:00",
                        f"attendance.{att_key}.source":       "Mobile Scanner"
                    }
                    attendance_col.update_one({"date": today}, {"$set": sync_upd})
                except Exception: pass

            # Extract the photo's Base64 data and file name
            raw_base64 = data['image'].split(',')[1] if 'image' in data and ',' in data['image'] else None
            filename = f"{t_str.replace(':','-')}_{match}_{mode}.jpg"
            
            # Synchronize attendance directly with PocketStore API (bounded worker pool)
            _bg_executor.submit(sync_punch_event, match, mode, t_str, today, emp_id_display, scanner_device_id)
            
            # Save proof photo
            try:
                path = os.path.join(ATTENDANCE_IMG_ROOT, today); os.makedirs(path, exist_ok=True)
                cv2.imwrite(os.path.join(path, f"{t_str.replace(':','-')}_{match}_{mode}.jpg"), frame)
            except: pass
            
            # Write an attendance log to a CSV file
            try:
                with open(LOG_FILE, 'a') as f: f.write(f"{today},{t_str},{match},{mode}\n")
            except: pass
            
            # Send the daily report only for checkout (deduplicated & bounded)
            if mode == 'OUT':
                _bg_executor.submit(_run_daily_report_once)
            
            # Generate the voice-alert message
            if mode == 'IN':
                msg = f"Welcome {match}, checked in successfully."
            elif mode == 'OUT':
                msg = f"Goodbye {match}, checked out successfully."
            elif mode == 'LUNCH_IN':
                msg = f"Lunch break started for {match}."
            elif mode == 'LUNCH_OUT':
                msg = f"Welcome back {match}, lunch break ended."
            else:
                msg = f"{match} !"

            _audit(
                f"PUNCH_{mode}",
                f"{mode} Punch Recorded",
                status="SUCCESS",
                category="ATTENDANCE",
                emp_id=emp_id_display,
                emp_name=match,
                branch=scanner_branch_raw,
                device_id=scanner_device_id,
                message=msg,
                details={
                    "mode": mode,
                    "time": t_str,
                    "date": today,
                    "score": round(best_score, 4),
                    "status_type": s,
                    "total_work": total_work_str
                }
            )

            # Return the JSON response
            return jsonify({
                "success": True, 
                "message": msg, 
                "name": match,
                "emp_id": emp_id_display,
                "mode": mode,
                "voice": True
            })

        # handles unknown face (give distance guidance if face was borderline too far or too close)
        if face_ratio < 0.34:
            return jsonify({
                "success": False,
                "voice": True,
                "guidance": "COME_CLOSER",
                "message": "Too far, please come closer."
            })
        if face_ratio > 0.62:
            return jsonify({
                "success": False,
                "voice": True,
                "guidance": "MOVE_BACK",
                "message": "Too close, please move back."
            })
        _audit(
            "UNREGISTERED_FACE",
            "Unregistered Face Detected",
            status="WARNING",
            category="SECURITY",
            device_id=(data.get("device_id") or request.headers.get("X-Device-ID") or "").strip(),
            message="Scanned face did not match any registered employee.",
            details={"best_score": round(best_score, 4)}
        )
        return jsonify({
            "success": False,
            "not_registered": True,
            "score": round(best_score, 4),
            "message": "Not Registered",
            "voice": True,
            "speech": "You are not registered."
        })

    except HTTPException as he:
        return jsonify({"success": False, "message": he.description}), he.code
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": f"Server Error: {str(e)}"}), 500


# edit an employee's attendance record, restrict HR from changing attendance timings, and change an employee's name across SQLite and MongoDB.

#The request could contain an employee name, a date, and the fields to update
#It first finds the attendance document for the specified date
@bp.route('/update_attendance', methods=['POST'])
def update_attendance():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'attendance_write')
    if perm_err:
        return perm_err

    data = request.json or {}      #Read the incoming JSON data
    name, date_query, updates = data.get('name'), data.get('date'), data.get('updates', {})
    new_name = data.get('newName', '').strip()
    
    # Find the attendance record for the date
    day_data = attendance_col.find_one({"date": date_query})

    #no attendance document for that date, this code creates one
    if not day_data:
        attendance_col.insert_one({"date": date_query, "attendance": {}})
        day_data = {"date": date_query, "attendance": {}}
    
    #fetch the attendance record for the given name
    record = day_data.get("attendance", {}).get(name, {})

    #If the employee has no existing record for that date, the function creates a temporary Python dictionary with default values
    if not record:
        # If record doesn't exist, initialize a blank one instead of erroring
        record = {"name": name, "history": [], "status_type": "Absent"}
    
    # Access Control: HR cannot edit timings
    if data.get('role') == 'hr':
        for k in ['IN', 'OUT', 'LUNCH_IN', 'LUNCH_OUT']:
            if k in updates and updates[k] != record.get(k, ''):
                _audit(
                    "ATTENDANCE_EDIT_DENIED",
                    "HR blocked from editing attendance timings",
                    status="REJECTED",
                    category="SECURITY",
                    auth=auth,
                    emp_name=name or "",
                    message="HR cannot edit timings",
                    details={"date": date_query, "field": k}
                )
                return jsonify({"success": False, "message": "HR cannot edit timings"})

    # Handle Name Change (Bulk update across PostgreSQL)
    if new_name and new_name != name:
        try:
            # 1. Update PostgreSQL employees
            if registered_faces_col is not None:
                registered_faces_col.update_one({"name": name.strip()}, {"$set": {"name": new_name.strip()}})
            ai.reload_brain()
            
            # 2. Update all MongoDB documents
            # Find all docs where the old name exists
            docs_to_update = list(attendance_col.find({f"attendance.{name}": {"$exists": True}}))
            for doc in docs_to_update:
                att_entry = doc['attendance'].get(name)
                if att_entry:
                    att_entry['name'] = new_name
                    attendance_col.update_one(
                        {"_id": doc["_id"]}, 
                        {
                            "$unset": {f"attendance.{name}": ""},
                            "$set": {f"attendance.{new_name}": att_entry}
                        }
                    )
            
            # Update local name variable for the rest of the current update logic
            name = new_name
        except Exception as e:
            print(f"Error during bulk name update: {e}")
            return jsonify({"success": False, "message": f"Name update failed: {e}"})

    # Update individual fields for the SPECIFIC date requested
    day_data = attendance_col.find_one({"date": date_query})
    if day_data:
        record = day_data.get("attendance", {}).get(name, {})
        if not record:
            record = {"name": name, "history": [], "status_type": "Absent"}
        
        for k, v in updates.items(): record[k] = v
        
        # Rebuild history list from the manually edited timing fields
        #Creates an empty list to store the employee's attendance punch history.
        new_hist = []
        if record.get('IN') and record['IN'] not in ['-', '--:--:--', '']:
            new_hist.append({"time": record['IN'], "mode": "IN"})
        if record.get('LUNCH_IN') and record['LUNCH_IN'] not in ['-', '--:--:--', '']:
            new_hist.append({"time": record['LUNCH_IN'], "mode": "LUNCH_IN"})
        if record.get('LUNCH_OUT') and record['LUNCH_OUT'] not in ['-', '--:--:--', '']:
            new_hist.append({"time": record['LUNCH_OUT'], "mode": "LUNCH_OUT"})
        if record.get('OUT') and record['OUT'] not in ['-', '--:--:--', '']:
            new_hist.append({"time": record['OUT'], "mode": "OUT"})
            
        #sort history by line
        try:
            new_hist.sort(key=lambda x: x['time'])
        except:
            pass

        #Save the rebuilt history in the record
        record['history'] = new_hist
        
        #Determine whether to reuse saved group rules
        today_str = datetime.now().strftime('%Y-%m-%d')
        saved_rules = record.get("group_rules")
        if date_query < today_str and saved_rules:
            if "_id" in saved_rules:
                saved_rules = {k: v for k, v in saved_rules.items() if k != "_id"}
            group_rules = saved_rules

        else:
            emp_upd_doc = registered_faces_col.find_one({"name": name.strip()}) if registered_faces_col is not None else None
            emp_group = emp_upd_doc.get("group_name", "Default") if emp_upd_doc else "Default"
            group_rules = resolve_group_rules(emp_group)

        # attendance record is recalculated using the updated times and the selected group rules.
        enhanced = get_enhanced_record(name, date_query, record, group_rules=group_rules)
        
        # Respect manual status overrides: these are set when no biometric punch exists
        MANUAL_STATUS_TYPES = ('On Leave', 'Absent', 'Remote Work', 'Out of Office')
        if 'status_type' in updates and updates['status_type'] in MANUAL_STATUS_TYPES and (not record.get('IN') or record['IN'] in ['-', '--:--:--', '']):
            enhanced['status_type'] = updates['status_type']
            if updates['status_type'] in ('Remote Work', 'Out of Office', 'On Leave'):   #EMPLOYEE IS ON LEAVE
                enhanced['manual_status'] = updates['status_type']   # persists through recalc
            else:                                         #EMPLOYEE IS MARKED AS ABSENT
                enhanced.pop('manual_status', None)   # clear override when set back to Absent
            
        enhanced['source'] = 'Frontend Edit'   #Mark the record as a frontend edit
        attendance_col.update_one({"date": date_query}, {"$set": {f"attendance.{name}": enhanced}})   #Save the updated attendance record

    _audit(
        "ATTENDANCE_UPDATED",
        f"Manual attendance edit for {name}",
        status="SUCCESS",
        category="ATTENDANCE",
        auth=auth,
        emp_name=name or "",
        message=f"Updated attendance for {name} on {date_query}",
        details={
            "date": date_query,
            "updates": updates,
            "renamed_from": data.get('name') if new_name and new_name != data.get('name') else None
        }
    )
    _bg_executor.submit(_run_daily_report_once)   #Run background tasks 
    return jsonify({"success": True, "message": "Updated Successfully"})   #Return success response

#alculates an employee's attendance statistics for a selected month or date range.
#It calculates total working hours, expected working hours, present and absent days, and counts special attendance statuses such as overtime, early exit, late arrival, half day, short leave, and missing punch.

@bp.route('/get_employee_stats')
def get_employee_stats():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employee_history')
    if perm_err:
        return perm_err

    name = request.args.get('name', '').strip()
    if not name:
        return jsonify({"success": False, "message": "Name required"}), 400

    month = request.args.get('month')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Get registration date for the employee from MongoDB (with SQLite fallback)
    req_emp_id = (request.args.get('emp_id') or '').strip()
    emp_doc = None
    emp_id_key = None
    if registered_faces_col is not None:
        if req_emp_id:
            emp_doc = registered_faces_col.find_one({"emp_id": int(req_emp_id) if req_emp_id.isdigit() else req_emp_id})
        else:
            emp_doc = registered_faces_col.find_one({"name": name.strip()})
    if emp_doc:
        reg_date = emp_doc.get("registration_date")
        emp_group = emp_doc.get("group_name", "Default") or "Default"
        is_active = emp_doc.get("is_active", 1)
        leave_date = emp_doc.get("leave_date")
        emp_company = (emp_doc.get("branch") or emp_doc.get("school_college") or "").strip()
        if emp_doc.get("emp_id") is not None:
            emp_id_key = str(emp_doc.get("emp_id")).strip()
    else:
        reg_date = None
        emp_group = 'Default'
        is_active = 1
        leave_date = None
        emp_company = ""

    if not auth["is_superadmin"]:
        caller_company = auth["school_college"].strip().lower()
        if emp_company and caller_company and emp_company.lower() != caller_company:
            return jsonify({
                "success": False,
                "error": "Forbidden",
                "message": f"Access denied. Employee '{name}' belongs to '{emp_company}', not '{auth['school_college']}'."
            }), 403

    #Choose which attendance records to retrieve
    query = {}
    if start_date and end_date:
        query["date"] = {"$gte": start_date, "$lte": end_date}
    elif month:
        query["date"] = {"$regex": f"^{month}"}
    else:
        # Default to current month if nothing provided
        query["date"] = {"$regex": f"^{datetime.now().strftime('%Y-%m')}"}
    
    cursor = list(attendance_col.find(query))  #Fetch the attendance documents
    holidays_set = {h['date'] for h in holidays_col.find()} if holidays_col is not None else set()
    today_str = datetime.now().strftime('%Y-%m-%d')
    live_group_rules = resolve_group_rules(emp_group)
    

    # Initialize the statistics counters
    total_sec = 0
    present_dates = set()
    all_dates = set()  # Track all dates seen in cursor BEFORE exhaustion
    overtime_days = 0
    early_exit_days = 0
    short_leave_days = 0
    half_day_days = 0
    late_arrival_days = 0
    missing_punch_days = 0
    expected_work_sec = 0
    from core.time_utils import parse_expected_hours
    
    #Process each attendance document
    for doc in cursor:
        doc_date = doc['date']
        if reg_date and doc_date < reg_date:
            continue   #tatement skips the rest of the current iteration and moves to the next document.
        

        #Retrieve the employee's attendance data
        att_data = None
        if isinstance(doc.get("attendance"), dict):
            att_data = (doc["attendance"].get(emp_id_key) if emp_id_key else None) or doc["attendance"].get(name) or doc["attendance"].get(name + " ")


        #Skip processing for inactive employees on leave
        if not is_active and leave_date and doc_date >= leave_date:
            continue
            
        all_dates.add(doc_date)  # Collect BEFORE cursor exhaustion
            
        #Identify Sundays and holidays
        dt = datetime.strptime(doc_date, '%Y-%m-%d')
        is_sunday = dt.weekday() == 6
        is_holiday = doc_date in holidays_set

        #Select the attendance rules for each date
        date_rules = None
        if att_data and doc_date < today_str and "group_rules" in att_data:
            date_rules = att_data.get("group_rules")
            if date_rules and "_id" in date_rules:
                date_rules = {k: v for k, v in date_rules.items() if k != "_id"}
        
        if not date_rules:
            date_rules = live_group_rules or DEFAULT_GROUP_RULES

            #Calculate expected working hours
        if not is_sunday and not is_holiday:
            expected_hrs = parse_expected_hours(date_rules.get("expected_hours", 8) if date_rules else 8)
            expected_work_sec += expected_hrs * 3600   #Expected working time is accumulated only for dates that are neither Sundays nor holidays

            #Recalculate attendance and count present days
        if att_data:
            enhanced = get_enhanced_record(name, doc_date, att_data, group_rules=date_rules, is_holiday=is_holiday)
            status = enhanced.get("status_type", "Absent")
            if status not in ["Absent", "Sunday", "Holiday", "Not Registered", "-"]:
                present_dates.add(doc_date)
            total_sec += to_sec(enhanced.get("total_work", "00:00:00"))   #Calculate actual working time
            #Count special attendance statuses
            if status == "Overtime":
                overtime_days += 1
            elif status == "Early Exit":
                early_exit_days += 1
            elif status == "Short Leave":
                short_leave_days += 1
            elif status == "Half Day":
                half_day_days += 1
            elif status == "Late Arrival":
                late_arrival_days += 1
            elif status == "Missing Punch":
                missing_punch_days += 1

    expected_work_sec = int(expected_work_sec)    #Convert expected working time to seconds

    # Use all_dates collected during loop (cursor is now exhausted, cannot re-iterate)
    working_days = sorted(all_dates)
    absent_dates = []

    #Identify absent days
    for d_str in working_days:
        if d_str not in present_dates:
            dt = datetime.strptime(d_str, '%Y-%m-%d')
            is_sunday = dt.weekday() == 6
            is_holiday = d_str in holidays_set
            if not is_sunday and not is_holiday:  
                absent_dates.append(d_str)    #Identify absent days by checking if the date is not in present_dates and is not a Sunday or holiday
    
    #Return the calculated statistics
    return jsonify({
        "success": True, "name": name, 
        "total_work": f"{total_sec//3600}h {(total_sec%3600)//60}m",
        "total_work_sec": total_sec,
        "total_expected_work": f"{expected_work_sec//3600}h {(expected_work_sec%3600)//60}m",
        "total_expected_work_sec": expected_work_sec,
        "present_days": len(present_dates),
        "absent_days": len(absent_dates),
        "absent_dates": sorted(absent_dates),
        "overtime_days": overtime_days,
        "early_exit_days": early_exit_days,
        "short_leave_days": short_leave_days,
        "half_day_days": half_day_days,
        "late_arrival_days": late_arrival_days,
        "missing_punch_days": missing_punch_days
    })


#Manages the list of email recipients who receive attendance reports
@bp.route('/api/recipients', methods=['GET', 'POST', 'DELETE'])
def manage_recipients():
    if request.method == 'GET': return jsonify([r['email'] for r in recipients_col.find()])
    if request.method == 'POST':
        email_val = request.json.get('email')
        recipients_col.insert_one({"email": email_val})
        _audit("RECIPIENT_ADDED", f"Added report recipient: {email_val}", status="SUCCESS", category="ADMIN", details={"email": email_val})
        return jsonify({"success": True})
    if request.method == 'DELETE':
        email_val = request.args.get('email')
        recipients_col.delete_one({"email": email_val})
        _audit("RECIPIENT_REMOVED", f"Removed report recipient: {email_val}", status="SUCCESS", category="ADMIN", details={"email": email_val})
        return jsonify({"success": True})

#Manages the list of holidays
@bp.route('/api/holidays', methods=['GET', 'POST', 'DELETE'])
def manage_holidays():
    if request.method == 'GET': return jsonify(list(holidays_col.find({}, {"_id": 0})))
    if request.method == 'POST':
        holidays_col.update_one({"date": request.json['date']}, {"$set": request.json}, upsert=True)
        _audit("HOLIDAY_SAVED", f"Saved holiday on {request.json.get('date')}", status="SUCCESS", category="ADMIN", details=request.json)
        return jsonify({"success": True})
    if request.method == 'DELETE':
        h_date = request.args.get('date')
        holidays_col.delete_one({"date": h_date})
        _audit("HOLIDAY_DELETED", f"Deleted holiday on {h_date}", status="SUCCESS", category="ADMIN", details={"date": h_date})
        return jsonify({"success": True})

#Manages the list of 
#For example, different departments or teams may have different shift timings.
@bp.route('/api/groups', methods=['GET', 'POST', 'DELETE'])
def manage_groups():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'shift_groups')
    if perm_err:
        return perm_err

    if request.method == 'GET':
        if auth["is_superadmin"]:
            company = (request.args.get('school_college') or request.args.get('company') or '').strip()
            if company.lower() in ["all", "all organizations", "all companies", "all companies (combined)", "none"]:
                company = ""
        else:
            company = auth["school_college"]
        
        try:
            if company:
                # Query groups specifically for this organization
                groups = list(groups_col.find({"school_college": company}, {"_id": 0})) if groups_col is not None else []
                # Every company must have their own Default group
                has_default = any(g.get("group_name") == "Default" for g in groups)
                if not has_default:
                    default_g = {
                        "group_name": "Default",
                        "shift_in": "09:00",
                        "lunch_in": "13:00",
                        "lunch_out": "13:45",
                        "shift_out": "18:00",
                        "expected_hours": "08:15:00",
                        "ecn_code": "",
                        "school_college": company
                    }
                    if groups_col is not None:
                        try:
                            groups_col.insert_one(default_g)
                        except: pass
                        if "_id" in default_g:
                            del default_g["_id"]
                    groups.insert(0, default_g)
                return jsonify(groups)
            else:
                # Global overview for SuperAdmin
                groups = list(groups_col.find({}, {"_id": 0})) if groups_col is not None else []
                if not groups:
                    groups = [{"group_name": "Default", "shift_in": "09:00", "lunch_in": "13:00", "lunch_out": "13:45", "shift_out": "18:00", "expected_hours": "08:15:00", "ecn_code": "", "school_college": ""}]
                return jsonify(groups)
        except Exception:
            return jsonify([{"group_name": "Default", "shift_in": "09:00", "lunch_in": "13:00", "lunch_out": "13:45", "shift_out": "18:00", "expected_hours": "08:15:00", "ecn_code": "", "school_college": company or ""}])

    # add or update group
    if request.method == 'POST':
        data = request.json or {}
        group_name = data.get('group_name', '').strip()
        if auth["is_superadmin"]:
            school_college = (data.get('school_college') or '').strip()
        else:
            school_college = auth["school_college"]

        if not group_name:
            return jsonify({"success": False, "message": "Group name is required"}), 400
        ecn_code = (data.get('ecn_code') or '').strip().upper()
        if group_name == 'Default':
            ecn_code = ""

        prefix, start_num, digits_len = parse_ecn(ecn_code)
        base_ecn = format_ecn(prefix, start_num, digits_len) if start_num else ""
        data['ecn_code'] = base_ecn
        data['school_college'] = school_college
        if groups_col is not None:
            groups_col.update_one({"group_name": group_name, "school_college": school_college}, {"$set": data}, upsert=True)

        # Automatically sequence all existing members of this group in ascending order
        if base_ecn and group_name != 'Default':
            sequence_group_members(group_name, base_ecn)
        elif group_name == 'Default':
            filter_upd = {"group_name": "Default"}
            if school_college:
                filter_upd["school_college"] = school_college
            if registered_faces_col is not None:
                registered_faces_col.update_many(filter_upd, {"$set": {"ecn_code": ""}})
        _audit(
            "GROUP_SAVED",
            f"Saved shift group '{group_name}'",
            status="SUCCESS",
            category="ADMIN",
            auth=auth,
            branch=school_college,
            message=f"Saved group {group_name}",
            details={"group_name": group_name, "ecn_code": base_ecn}
        )
        return jsonify({"success": True, "ecn_code": base_ecn})
        
    # delete group
    if request.method == 'DELETE':
        group_name = request.args.get('group_name')
        if group_name == 'Default': 
            return jsonify({"success": False, "message": "Cannot delete Default"})
        if auth["is_superadmin"]:
            company = (request.args.get('school_college') or request.args.get('company') or '').strip()
        else:
            company = auth["school_college"]
        del_query = {"group_name": group_name}
        if company:
            del_query["school_college"] = company
        if groups_col is not None:
            groups_col.delete_one(del_query)
        _audit(
            "GROUP_DELETED",
            f"Deleted shift group '{group_name}'",
            status="SUCCESS",
            category="ADMIN",
            auth=auth,
            branch=company,
            message=f"Deleted group {group_name}",
            details={"group_name": group_name}
        )
        return jsonify({"success": True})


#Retrieves the list of registered employees (optionally filtered by company)
@bp.route('/api/employees', methods=['GET'])
def get_employees():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employees_read')
    if perm_err:
        return perm_err

    if auth["is_superadmin"]:
        company = (request.args.get('school_college') or request.args.get('company') or '').strip()
        if company.lower() in ["all", "all organizations", "all companies", "none"]:
            company = ""
    else:
        company = auth["school_college"]

    status = (request.args.get('status') or 'active').strip().lower()
    maybe_sync_pocketstore_staff(cache_ttl=60, force=False, timeout=4)
    print(f"[DEBUG get_employees] company={repr(company)}, status={repr(status)}")
    emps = []
    if registered_faces_col is not None:
        query = {}
        if status == 'active':
            query["is_active"] = 1
        elif status == 'inactive':
            query["is_active"] = 0
        if company:
            clean_comp = company.strip()
            num_part = re.sub(r'[^0-9]', '', clean_comp)
            if num_part:
                regex_pattern = f"(?i)^(\\s*branch\\s*{num_part}\\s*|{num_part})$"
                query["school_college"] = {"$regex": regex_pattern}
            else:
                query["school_college"] = {"$regex": f"^{re.escape(clean_comp)}$", "$options": "i"}
        docs = list(registered_faces_col.find(query).sort([("emp_id", 1), ("name", 1)]))
        emps = [{
            "id": d.get("id"),
            "name": d.get("name", "").strip(),
            "reg_date": d.get("registration_date", ""),
            "group_name": d.get("group_name", "Default") or "Default",
            "school_college": d.get("school_college", "") or "",
            "ecn_code": d.get("ecn_code", "") or "",
            "is_active": d.get("is_active", 1),
            "has_face": bool(d.get("avg_embedding") is not None),
            "leave_date": d.get("leave_date"),
            "emp_id": d.get("emp_id"),
            "updated_at": d.get("updated_at", "")
        } for d in docs]
    return jsonify(emps)

# Create new employee
@bp.route('/api/create_employee', methods=['POST'])
def create_employee():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employees_write')
    if perm_err:
        return perm_err

    data = request.json or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({"success": False, "message": "Employee name is required"}), 400

    if auth["is_superadmin"]:
        company = (data.get('school_college') or '').strip()
    else:
        company = auth["school_college"]
    group_name = data.get('group_name') or 'Default'
    ecn_code = (data.get('ecn_code') or '').strip().upper()
    reg_date = data.get('registration_date') or datetime.now().strftime('%Y-%m-%d')

    if not ecn_code and data.get('emp_id') is not None and str(data.get('emp_id')).strip() != "":
        ecn_code = str(data.get('emp_id')).strip()
    elif not ecn_code and group_name != 'Default':
        try:
            ecn_code = get_next_group_ecn(group_name)
        except: pass

    # Disallow duplicate ECN code
    if ecn_code:
        duplicate_emp = None
        if registered_faces_col is not None:
            docs = list(registered_faces_col.find({"ecn_code": ecn_code}))
            for d in docs:
                emp_name = d.get("name", "").strip()
                emp_comp = (d.get("school_college") or "").strip()
                if emp_name.lower() != name.lower():
                    if not company or not emp_comp or company.lower() == emp_comp.lower():
                        duplicate_emp = emp_name
                        break

        if duplicate_emp:
            return jsonify({
                "success": False,
                "message": f"Duplicate ECN Code: '{ecn_code}' is already assigned to '{duplicate_emp}'. Duplicate key not allowed."
            }), 400

    emp_id = data.get('emp_id')
    device_id = (data.get('device_id') or '').strip() or 'DEVICE-01'
    branch = (data.get('branch') or '').strip()

    saved_doc = {
        "name": name,
        "registration_date": reg_date,
        "school_college": branch or company,
        "group_name": group_name,
        "ecn_code": ecn_code or (str(emp_id) if emp_id else ""),
        "is_active": 1,
        "leave_date": None,
        "emp_id": int(emp_id) if emp_id else None,
        "device_id": device_id,
        "branch": branch
    }
    if registered_faces_col is not None:
        upsert_filter = {"emp_id": int(emp_id)} if emp_id and str(emp_id).isdigit() else {"name": name}
        registered_faces_col.update_one(upsert_filter, {"$set": saved_doc}, upsert=True)
    _audit(
        "EMPLOYEE_CREATED",
        f"Created employee {name}",
        status="SUCCESS",
        category="EMPLOYEE",
        auth=auth,
        emp_id=str(emp_id or ""),
        emp_name=name,
        branch=branch or company,
        device_id=device_id,
        message=f"Employee {name} created",
        details={"group_name": group_name, "ecn_code": saved_doc.get("ecn_code", "")}
    )
    return jsonify({"success": True, "message": f"Employee {name} added successfully", "employee": saved_doc})

# Read-only active device info for Register UI display (scoped by branch when provided)
@bp.route('/api/devices/current', methods=['GET'])
def get_current_device_info():
    dev_id = (request.args.get('device_id') or request.headers.get('X-Device-ID') or '').strip()
    imei = normalize_imei(request.args.get('imei') or request.headers.get('X-Device-IMEI') or '')
    branch_arg = (request.args.get('branch') or '').strip()
    target_br_norm = _normalize_branch(branch_arg)

    info = None
    if dev_id or imei:
        cand = resolve_device_identity(device_id=dev_id, imei=imei, include_inactive=True)
        if cand:
            if not target_br_norm or _normalize_branch(cand.get("branch")) == target_br_norm:
                info = cand

    if not info and target_br_norm:
        try:
            all_devs = list_devices(include_inactive=False).get("devices", [])
            for d in all_devs:
                if _normalize_branch(d.get("branch")) == target_br_norm:
                    info = d
                    break
        except Exception:
            info = None

    if not info and not target_br_norm:
        fallback_id = dev_id or os.getenv('POCKETSTORE_DEVICE_ID') or 'DEVICE-01'
        info = resolve_device_identity(device_id=fallback_id, imei=imei, include_inactive=True)

    if info:
        return jsonify({
            "success": True,
            "registered": True,
            "device_id": info.get("device_id", dev_id),
            "device_name": info.get("device_name", ""),
            "imei": info.get("imei", ""),
            "branch": info.get("branch", ""),
            "is_active": int(info.get("is_active", 1)),
        })
    return jsonify({
        "success": True,
        "registered": False,
        "device_id": "" if target_br_norm else (dev_id or 'DEVICE-01'),
        "device_name": "",
        "imei": "",
        "branch": branch_arg or "",
        "is_active": 0 if target_br_norm else 1,
    })

# Trusted Scanner Device-to-Branch Registration endpoint (Admin/SuperAdmin only)
@bp.route('/api/devices/register', methods=['POST'])
def register_device_branch():
    auth, err = get_request_auth()
    if err:
        return err
    data = request.get_json(silent=True) or {}
    device_id = str(data.get('device_id') or '').strip()
    imei = data.get('imei')
    device_name = data.get('device_name')
    if not device_id:
        return jsonify({"success": False, "message": "device_id is required"}), 400
    if auth["is_superadmin"]:
        target_branch = str(data.get('branch') or '').strip()
    else:
        target_branch = str(auth.get("school_college") or '').strip()
    if not _normalize_branch(target_branch):
        return jsonify({"success": False, "message": "A valid branch is required to bind a scanner device"}), 400
    try:
        if imei is not None or device_name is not None:
            saved = register_or_update_device(
                device_id=device_id,
                branch=target_branch,
                imei=imei,
                device_name=device_name,
                updated_by=auth.get("username", ""),
                is_active=1,
                require_imei=False,
                create_only=False,
            )
            saved_imei = saved.get("imei", "")
        else:
            set_device_branch(device_id, target_branch, updated_by=auth.get("username", ""))
            saved_imei = ""
        _audit(
            "DEVICE_REGISTERED",
            f"Bound scanner {device_id} to {target_branch}",
            status="SUCCESS",
            category="DEVICE",
            auth=auth,
            branch=target_branch,
            device_id=device_id,
            message=f"Scanner device {device_id} bound to branch {target_branch}",
            details={"imei": saved_imei} if saved_imei else None
        )
        return jsonify({"success": True, "device_id": device_id, "branch": target_branch, "imei": saved_imei})
    except ValueError as ve:
        msg = str(ve)
        status_code = 409 if "already registered" in msg.lower() else 400
        return jsonify({"success": False, "message": msg}), status_code
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

# PocketStore Staff List endpoint (fetches, syncs via Prisma ORM, and marks registered faces)
@bp.route('/api/pocketstore/staff', methods=['GET'])
def get_pocketstore_staff():
    branch = request.args.get('branch', '').strip() or None
    device_id = request.args.get('device_id', '').strip() or None
    include_deleted = request.args.get('include_deleted', '0').strip() == '1'
    try:
        res = fetch_pocketstore_staff(device_id=device_id, branch=branch, include_deleted=include_deleted)
        if res.get("success") and isinstance(res.get("staff"), list):
            reg_ecns = set()
            reg_legacy_emp_ids = set()
            reg_names = set()
            if registered_faces_col is not None:
                try:
                    for doc in registered_faces_col.find({}, {"ecn_code": 1, "emp_id": 1, "name": 1, "avg_embedding": 1, "is_active": 1}):
                        raw_act = doc.get("is_active")
                        is_act = 1 if raw_act is None else int(raw_act)
                        if is_act != 1 or doc.get("avg_embedding") is None:
                            continue
                        doc_ecn = str(doc.get("ecn_code") or "").strip()
                        if doc_ecn:
                            reg_ecns.add(doc_ecn)
                        elif doc.get("emp_id") is not None:
                            reg_legacy_emp_ids.add(str(doc.get("emp_id")).strip())
                        elif doc.get("name"):
                            reg_names.add(str(doc.get("name")).strip().lower())
                except Exception:
                    pass
            for s in res["staff"]:
                ecn = str(s.get("ecn_code") or s.get("id") or "").strip()
                eid = str(s.get("emp_id") or "").strip()
                sname = str(s.get("name") or "").strip().lower()
                if ecn and ecn in reg_ecns:
                    s["is_registered"] = True
                elif not ecn and eid and eid in reg_legacy_emp_ids:
                    s["is_registered"] = True
                else:
                    s["is_registered"] = bool(not ecn and not eid and sname in reg_names)
        return jsonify(res)
    except Exception as e:
        return jsonify({"success": False, "message": str(e), "staff": []}), 500


@bp.route('/api/staff/sync', methods=['POST', 'GET'])
def api_sync_external_staff():
    auth, err = get_request_auth()
    if err:
        return err
    branch = (request.args.get('branch') or (request.get_json(silent=True) or {}).get('branch') or '').strip() or None
    if not auth.get("is_superadmin") and not branch:
        branch = (auth.get("school_college") or '').strip() or None
    res = fetch_pocketstore_staff(branch=branch, include_deleted=True)
    if not res.get("success"):
        return jsonify(res), 502
    return jsonify({
        "success": True,
        "count": res.get("count", 0),
        "sync_stats": res.get("sync_stats", {}),
    })

# Update employee metadata (group, ecn, company)
@bp.route('/api/update_employee_meta', methods=['POST'])
def update_employee_meta():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employees_write')
    if perm_err:
        return perm_err

    data = request.json or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({"success": False, "message": "Name is required"}), 400
    
    if auth["is_superadmin"]:
        company = (data.get('school_college') or '').strip()
    else:
        company = auth["school_college"]
    upd = {}
    if 'group_name' in data: upd['group_name'] = data['group_name']
    if 'school_college' in data: upd['school_college'] = data['school_college']
    if 'is_active' in data: upd['is_active'] = int(data['is_active'])
    if 'leave_date' in data: upd['leave_date'] = data['leave_date']

    # Check if employee already has a registered ECN code
    existing_ecn = ""
    if registered_faces_col is not None:
        doc = registered_faces_col.find_one({"name": name})
        if doc:
            existing_ecn = (doc.get("ecn_code") or "").strip().upper()

    if 'ecn_code' in data:
        new_ecn = (data.get('ecn_code') or '').strip().upper()
        # If employee already has a registered ECN, it cannot be edited
        if existing_ecn:
            if new_ecn != existing_ecn:
                return jsonify({
                    "success": False,
                    "message": f"ECN code is already registered ({existing_ecn}) and cannot be edited once provided."
                }), 400
            upd['ecn_code'] = existing_ecn
        else:
            if new_ecn:
                duplicate_emp = None
                if registered_faces_col is not None:
                    docs = list(registered_faces_col.find({"ecn_code": new_ecn}))
                    for d in docs:
                        emp_name = d.get("name", "").strip()
                        emp_comp = (d.get("school_college") or "").strip()
                        if emp_name.lower() != name.lower():
                            if not company or not emp_comp or company.lower() == emp_comp.lower():
                                duplicate_emp = emp_name
                                break

                if duplicate_emp:
                    return jsonify({
                        "success": False,
                        "message": f"Duplicate ECN Code: '{new_ecn}' is already assigned to '{duplicate_emp}'. Duplicate key not allowed."
                    }), 400
            upd['ecn_code'] = new_ecn

    if registered_faces_col is not None:
        registered_faces_col.update_one({"name": name}, {"$set": upd})
    _audit(
        "EMPLOYEE_UPDATED",
        f"Updated metadata for {name}",
        status="SUCCESS",
        category="EMPLOYEE",
        auth=auth,
        emp_name=name,
        branch=company,
        message=f"Updated fields: {', '.join(sorted(upd.keys())) or 'none'}",
        details=upd
    )
    return jsonify({"success": True, "message": f"Employee {name} updated successfully"})

#Fetches unique schools/colleges from registered admins & employees
@bp.route('/api/schools', methods=['GET'])
def get_schools():
    schools = set()
    try:
        if users_col is not None:
            for u in users_col.find({"school_college": {"$exists": True, "$ne": ""}}, {"school_college": 1}):
                s = u.get("school_college", "").strip()
                if s and s.lower() not in ['all organizations', 'all companies']:
                    schools.add(s)
        if registered_faces_col is not None:
            for s in registered_faces_col.distinct("school_college"):
                if s and s.strip() and s.strip().lower() not in ['all organizations', 'all companies']:
                    schools.add(s.strip())
    except Exception as e:
        print("Error fetching schools", e)
    return jsonify({"success": True, "schools": sorted(list(schools))})

#Provides multi-company high-level overview for SuperAdmin
@bp.route('/api/companies_overview', methods=['GET'])
def api_companies_overview():
    try:
        today_str = datetime.now().strftime('%Y-%m-%d')
        all_emps = []
        if registered_faces_col is not None:
            all_emps = [(d.get("name", ""), d.get("school_college", ""), d.get("is_active", 1)) for d in registered_faces_col.find({}, {"name": 1, "school_college": 1, "is_active": 1})]

        att_doc = attendance_col.find_one({"date": today_str}) if attendance_col is not None else None
        att_data = att_doc.get("attendance", {}) if att_doc else {}

        admins_map = {}
        if users_col is not None:
            for u in users_col.find({"school_college": {"$exists": True, "$ne": ""}}):
                s = u.get("school_college", "").strip()
                if s:
                    admins_map[s.lower()] = {
                        "name": u.get("name", u.get("username", "")),
                        "username": u.get("username", ""),
                        "status": u.get("status", "active"),
                        "school_college": s
                    }

        companies_set = set(admins_map.keys())
        for _, school, _ in all_emps:
            if school and school.strip():
                companies_set.add(school.strip().lower())

        overview = []
        for comp_lower in sorted(list(companies_set)):
            canonical_name = comp_lower.title()
            for s, info in admins_map.items():
                if s == comp_lower:
                    canonical_name = info.get("school_college") or canonical_name
                    break
            if canonical_name == comp_lower.title():
                for _, school, _ in all_emps:
                    if school and school.strip().lower() == comp_lower:
                        canonical_name = school.strip()
                        break

            comp_emps = [e for e in all_emps if e[1] and e[1].strip().lower() == comp_lower and e[2] == 1]
            total_staff = len(comp_emps)
            
            p, l, o, a = 0, 0, 0, 0
            for emp_name, _, _ in comp_emps:
                name_clean = emp_name.strip()
                record = att_data.get(name_clean, {})
                s = record.get("status_type", "Absent")
                if s == 'Shift Done' or record.get('OUT'): o += 1
                elif s == 'On Lunch' or (record.get('LUNCH_IN') and not record.get('LUNCH_OUT')): l += 1
                elif s == 'Present' or 'Half Day' in s or s == 'Remote Work' or s == 'Out of Office' or record.get('IN'): p += 1
                else: a += 1

            admin_info = admins_map.get(comp_lower, {"name": "Unassigned", "username": "—", "status": "active"})
            overview.append({
                "company_name": canonical_name,
                "admin_name": admin_info.get("name", "Unassigned"),
                "admin_username": admin_info.get("username", "—"),
                "admin_status": admin_info.get("status", "active"),
                "total_staff": total_staff,
                "present": p,
                "on_break": l,
                "checked_out": o,
                "absent": a
            })

        return jsonify({"success": True, "companies": overview})
    except Exception as e:
        return jsonify({"success": False, "message": str(e), "companies": []}), 500

#Updates an employee's assigned group and automatically syncs their sequential ECN code
@bp.route('/api/update_employee_group', methods=['POST'])
def update_employee_group():
    data = request.json or {}
    name = data.get('name', '').strip()
    group_name = data.get('group_name', 'Default').strip()
    if not name: return jsonify({"success": False, "message": "Name required"})
    try:
        cur_doc = registered_faces_col.find_one({"name": name}) if registered_faces_col is not None else None
        cur_group = cur_doc.get("group_name", "Default") if cur_doc else "Default"
        cur_ecn = cur_doc.get("ecn_code", "") if cur_doc else ""

        if group_name == 'Default':
            new_ecn = ''
        elif cur_group == group_name and cur_ecn:
            new_ecn = cur_ecn
        else:
            new_ecn = get_next_group_ecn(group_name)

        if registered_faces_col is not None:
            registered_faces_col.update_one({"name": name}, {"$set": {"group_name": group_name, "ecn_code": new_ecn}})
        _audit(
            "EMPLOYEE_GROUP_UPDATED",
            f"Moved {name} to group {group_name}",
            status="SUCCESS",
            category="EMPLOYEE",
            emp_name=name,
            message=f"Assigned group {group_name}",
            details={"group_name": group_name, "ecn_code": new_ecn}
        )
        return jsonify({"success": True, "group_name": group_name, "ecn_code": new_ecn})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

#Batch assigns multiple employees to a group and automatically sets sequential ascending ECN codes
@bp.route('/api/batch_assign_group', methods=['POST'])
def batch_assign_group():
    data = request.json or {}
    names = data.get('names', [])
    group_name = data.get('group_name', 'Default').strip()
    if not names: return jsonify({"success": False, "message": "No names provided"})
    try:
        if group_name == 'Default':
            if registered_faces_col is not None:
                for n in names:
                    if n and n.strip():
                        registered_faces_col.update_one({"name": n.strip()}, {"$set": {"group_name": "Default", "ecn_code": ""}})
            _audit(
                "BATCH_GROUP_ASSIGNED",
                f"Batch assigned {len(names)} employees to Default",
                status="SUCCESS",
                category="EMPLOYEE",
                message=f"Assigned {len(names)} employees to Default",
                details={"names": names, "group_name": "Default"}
            )
            return jsonify({"success": True, "count": len(names), "group_name": group_name, "ecn_code": ""})

        group_doc = groups_col.find_one({"group_name": group_name}) if groups_col is not None else None
        base_ecn = (group_doc.get("ecn_code", "") if group_doc else "").strip()
        prefix, start_num, digits_len = parse_ecn(base_ecn)

        max_num = start_num - 1 if start_num else 0
        if start_num:
            if registered_faces_col is not None:
                for doc in registered_faces_col.find({"group_name": group_name, "ecn_code": {"$exists": True, "$ne": ""}}, {"ecn_code": 1}):
                    c_prefix, c_num, _ = parse_ecn(doc.get("ecn_code", ""))
                    if c_prefix == prefix and c_num > max_num:
                        max_num = c_num

        assigned_codes = []
        for n in names:
            if not n or not n.strip():
                continue
            clean_n = n.strip()
            cur_doc = registered_faces_col.find_one({"name": clean_n}) if registered_faces_col is not None else None
            if cur_doc and cur_doc.get("group_name") == group_name and cur_doc.get("ecn_code"):
                c_prefix, _, _ = parse_ecn(cur_doc.get("ecn_code", ""))
                if c_prefix == prefix:
                    continue  # already has a valid code in this group

            if start_num:
                next_num = max(start_num, max_num + 1)
                max_num = next_num
                emp_ecn = format_ecn(prefix, next_num, digits_len)
            else:
                emp_ecn = ""

            if registered_faces_col is not None:
                registered_faces_col.update_one({"name": clean_n}, {"$set": {"group_name": group_name, "ecn_code": emp_ecn}})
            assigned_codes.append(emp_ecn)

        _audit(
            "BATCH_GROUP_ASSIGNED",
            f"Batch assigned {len(names)} employees to {group_name}",
            status="SUCCESS",
            category="EMPLOYEE",
            message=f"Assigned {len(names)} employees to {group_name}",
            details={"names": names, "group_name": group_name, "ecn_codes": assigned_codes}
        )
        return jsonify({"success": True, "count": len(names), "group_name": group_name, "ecn_codes": assigned_codes})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})



# ─────────────────────────────────────────────────────────────────────────────
# BULK RECALCULATION — Fix every historical record in MongoDB
# ─────────────────────────────────────────────────────────────────────────────
_recalc_status = {"running": False, "done": False, "dates": 0, "records": 0, "updated": 0, "error": ""}

# recalculate attendance records for all employees across all dates, fix duplicate employee names, apply the correct group rules, and update changed records in the database.
def _run_recalculate_all():
    global _recalc_status
    _recalc_status.update({"running": True, "done": False, "dates": 0, "records": 0, "updated": 0, "error": ""})
    try:
        employees = {}
        if registered_faces_col is not None:
            employees = {
                d.get("name", "").strip(): {
                    "group_name": d.get("group_name", "Default") or "Default",
                    "reg_date":   d.get("registration_date"),
                    "is_active":  d.get("is_active", 1),
                    "leave_date": d.get("leave_date")
                }
                for d in registered_faces_col.find() if d.get("name")
            }

        #Load attendance group rules
        all_groups = {g['group_name']: g for g in groups_col.find()} if groups_col is not None else {}
        if "Default" not in all_groups:
            all_groups["Default"] = DEFAULT_GROUP_RULES.copy()
        today_str = datetime.now().strftime('%Y-%m-%d')

        # Retrieve all attendance documents and holidays once
        all_docs = list(attendance_col.find({}, {"_id": 1, "date": 1, "attendance": 1}))
        holidays_set = {h['date'] for h in holidays_col.find()} if holidays_col is not None else set()
        _recalc_status["dates"] = len(all_docs)

        #Define statuses that should not be recalculated
        SKIP_STATUSES = {'Disabled', '-', 'Not Registered', 'Sunday', 'Holiday'}

        #Process each attendance document
        for doc in all_docs:
            date_str = doc.get('date')
            if not date_str:
                continue

            raw_att = doc.get('attendance', {})
            if not raw_att:
                continue

            # ── Step 1: Merge duplicates / strip trailing spaces ──────────────
            merged = {}
            for raw_name, record in raw_att.items():
                clean = raw_name.strip()
                if clean not in merged:
                    merged[clean] = record
                else:
                    # Merge history
                    merged[clean]['history'] = sorted(
                        merged[clean].get('history', []) + record.get('history', []),
                        key=lambda x: x['time']
                    )

            # ── Step 2: Recalculate each employee ─────────────────────────────
            updated_att = {}
            doc_changed = (len(merged) != len(raw_att))  # name-cleanup already counts as change

            for name, record in merged.items():
                # Skip special placeholder statuses
                if record.get('status_type') in SKIP_STATUSES:
                    updated_att[name] = record
                    continue

                emp_data = employees.get(name, {})
                emp_group = emp_data.get('group_name', 'Default')

                # Use saved group_rules for historical dates, live rules for today
                saved_rules = record.get('group_rules')
                if date_str < today_str and saved_rules:
                    saved_rules = {k: v for k, v in saved_rules.items() if k != '_id'}
                    group_rules = saved_rules
                else:
                    group_rules = all_groups.get(emp_group) or all_groups.get('Default') or DEFAULT_GROUP_RULES
                    if group_rules and '_id' in group_rules:
                        group_rules = {k: v for k, v in group_rules.items() if k != '_id'}

                        #Recalculate the employee's attendance
                try:
                    enhanced = get_enhanced_record(name, date_str, record, group_rules=group_rules, is_holiday=(date_str in holidays_set))
                    _recalc_status["records"] += 1

                    # Detect any change worth writing back
                    if (enhanced.get('total_work') != record.get('total_work') or
                            enhanced.get('status_type') != record.get('status_type') or
                            enhanced.get('shift_total') != record.get('shift_total') or
                            'shift_total' not in record or
                            'time_short' not in record or
                            'total_work_live' not in record):
                        doc_changed = True

                    updated_att[name] = enhanced
                except Exception as ex:
                    print(f">> [RECALC] Error {name} on {date_str}: {ex}")
                    updated_att[name] = record

                #Update the attendance document if there were changes
            if doc_changed:
                attendance_col.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {"attendance": updated_att}}
                )
                _recalc_status["updated"] += 1

            #Handle exceptions
    except Exception as e:
        _recalc_status["error"] = str(e)
        print(f">> [RECALC ERROR] {e}")
    finally:
        _recalc_status["running"] = False
        _recalc_status["done"] = True
        print(f">> [RECALC] Done — {_recalc_status['records']} records across "
              f"{_recalc_status['dates']} dates, {_recalc_status['updated']} docs updated.")

#It defines API endpoints that allow the frontend to start recalculating attendance reports,
@bp.route('/api/recalculate_all', methods=['POST'])
def recalculate_all():
    global _recalc_status
    with _recalc_lock:
        if _recalc_status["running"]:
            return jsonify({"success": False, "message": "Recalculation already in progress"})
        _recalc_status["running"] = True
        threading.Thread(target=_run_recalculate_all, daemon=True, name="vibeid-recalc").start()
    return jsonify({"success": True, "message": "Recalculation started in background"})

#Get the status of the recalculation
@bp.route('/api/recalculate_all/status', methods=['GET'])
def recalculate_status():
    return jsonify(_recalc_status)

#accepts a file uploaded by the frontend and saves it to a server directory.
@bp.route('/api/upload_auto_report', methods=['POST'])
def upload_auto_report():

    if 'file' not in request.files: return jsonify({"success": False})
    file = request.files['file']
    path = os.path.join(AUTO_REPORT_DIR, file.filename)
    file.save(path)
    return jsonify({"success": True, "path": path})

#marks an employee as inactive in the database (soft delete only)
@bp.route('/api/delete_employee', methods=['POST'])
@bp.route('/api/stop_employee', methods=['POST'])
def stop_employee():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employees_write')
    if perm_err:
        return perm_err
    data = request.json or {}
    name = (data.get('name') or '').strip()
    emp_id_raw = data.get('emp_id')
    emp_id_str = str(emp_id_raw).strip() if emp_id_raw is not None else ""
    leave_date = data.get('leave_date') or datetime.now().strftime('%Y-%m-%d')
    if not name and not emp_id_str:
        return jsonify({"success": False, "message": "Name or emp_id required"}), 400
    try:
        if registered_faces_col is not None:
            flt = {"emp_id": int(emp_id_str) if emp_id_str.isdigit() else emp_id_str} if emp_id_str else {"name": name}
            registered_faces_col.update_one(flt, {"$set": {"is_active": 0, "leave_date": leave_date}})
        try:
            ai.reload_brain()
        except Exception as ai_e:
            print(f"[WARN] reload_brain error: {ai_e}")
        _audit(
            "EMPLOYEE_DEACTIVATED",
            f"Soft deleted {name or emp_id_str}",
            status="SUCCESS",
            category="EMPLOYEE",
            auth=auth,
            emp_id=emp_id_str,
            emp_name=name,
            message=f"Soft deleted (is_active=0), leave date: {leave_date}",
            details={"leave_date": leave_date, "soft_delete": True}
        )
        return jsonify({"success": True, "message": f"Employee {name or emp_id_str} soft-deleted (Inactive)"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

#reverses the deactivation operation
@bp.route('/api/reactivate_employee', methods=['POST'])
def reactivate_employee():
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'employees_write')
    if perm_err:
        return perm_err
    data = request.json or {}
    name = data.get('name', '').strip()
    if not name: return jsonify({"success": False, "message": "Name required"}), 400
    try:
        if registered_faces_col is not None:
            registered_faces_col.update_one({"name": name}, {"$set": {"is_active": 1, "leave_date": None}})
        try:
            ai.reload_brain()
        except Exception as ai_e:
            print(f"[WARN] reload_brain error: {ai_e}")
        _audit(
            "EMPLOYEE_REACTIVATED",
            f"Reactivated employee {name}",
            status="SUCCESS",
            category="EMPLOYEE",
            auth=auth,
            emp_name=name,
            message="Employee marked Active"
        )
        return jsonify({"success": True, "message": f"Employee {name} reactivated (Active)"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

#Log in
# Authenticate admin/manager using PocketStore login API
@bp.route('/api/login', methods=['POST'])
def api_login():
    data = request.json or {}
    email = (data.get('email') or data.get('username') or '').strip()
    password = data.get('password', '').strip()
    role = data.get('role', 'admin').strip()
    
    if not email or not password:
        return jsonify({"success": False, "message": "Email and password are required"}), 400

    # 1. Primary Authentication: PocketStore Admin / Manager Login API
    try:
        from services.pocketstore_sync import pocketstore_admin_login
        ps_res = pocketstore_admin_login(email=email, password=password)
        if ps_res and ps_res.get("success"):
            user_info = ps_res.get("user", {})
            u_name = user_info.get("username", email).lower()
            school = user_info.get("school_college", "")
            u_role = user_info.get("role", "admin")
            display_name = user_info.get("name", u_name)

            # Ensure user exists in users_col with API key for session scoping
            try:
                if users_col is not None:
                    existing = users_col.find_one({"username": u_name})
                    if existing:
                        api_key = existing.get("api_key") or generate_company_key(school or u_name)
                        users_col.update_one({"username": u_name}, {"$set": {
                            "name": display_name,
                            "school_college": school,
                            "role": u_role,
                            "api_key": api_key,
                            "status": "active"
                        }})
                    else:
                        api_key = generate_company_key(school or u_name)
                        users_col.insert_one({
                            "username": u_name,
                            "name": display_name,
                            "role": u_role,
                            "school_college": school,
                            "email": email,
                            "status": "active",
                            "api_key": api_key,
                            "allowed_apis": "*"
                        })
                    user_info["api_key"] = api_key
            except Exception as u_err:
                print(f"[PocketStore Login] Warning: users_col sync error (continuing): {u_err}")

            _audit(
                "LOGIN_SUCCESS",
                f"Admin login: {u_name}",
                status="SUCCESS",
                category="AUTH",
                actor_username=u_name,
                actor_role=u_role,
                branch=school,
                message="Logged in via PocketStore"
            )
            return jsonify(ps_res)
        elif ps_res and ps_res.get("raw") and (ps_res["raw"].get("status") in ["error", "fail"] or ps_res["raw"].get("success") is False):
            # PocketStore explicitly rejected credentials
            _audit(
                "LOGIN_FAILED",
                f"Failed login attempt for {email}",
                status="FAILED",
                category="AUTH",
                actor_username=email,
                message=ps_res.get("message", "Invalid PocketStore credentials")
            )
            return jsonify({
                "success": False,
                "message": ps_res.get("message", "Invalid PocketStore credentials"),
                "debug": ps_res.get("raw")
            }), 401
    except Exception as e:
        print(f"[PocketStore Login] Error calling PocketStore login: {e}")

    # Fallback support for emergency superadmin credentials if offline
    if email.lower() == 'superadmin' and password == 'superadmin123':
        _audit(
            "LOGIN_SUCCESS",
            "Fallback superadmin login",
            status="SUCCESS",
            category="AUTH",
            actor_username="superadmin",
            actor_role="superadmin",
            branch="All Organizations",
            message="Logged in via fallback credentials"
        )
        return jsonify({
            "success": True,
            "user": {
                "username": "superadmin",
                "role": "superadmin",
                "name": "Super Administrator",
                "school_college": "All Organizations",
                "email": "superadmin@pocketstore.local",
                "status": "active"
            }
        })

    error_msg = "Invalid PocketStore credentials"
    if 'ps_res' in locals() and ps_res:
        error_msg = ps_res.get("message") or error_msg
        raw_info = ps_res.get("raw")
        _audit(
            "LOGIN_FAILED",
            f"Failed login attempt for {email}",
            status="FAILED",
            category="AUTH",
            actor_username=email,
            message=error_msg
        )
        return jsonify({"success": False, "message": error_msg, "debug": raw_info}), 401
    _audit(
        "LOGIN_FAILED",
        f"Failed login attempt for {email}",
        status="FAILED",
        category="AUTH",
        actor_username=email,
        message=error_msg
    )
    return jsonify({"success": False, "message": error_msg}), 401

#report file and a list of email recipients, then sends the report as an attachment.
@bp.route('/api/send_report_email', methods=['POST'])
def api_send_report_email():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "No file part"})
    
    file = request.files['file']
    recipients_str = request.form.get('recipients', '')
    recipients = [r.strip() for r in recipients_str.split(',') if r.strip()]
    
    if not recipients:
        return jsonify({"success": False, "message": "No recipients provided"})

    # Save the file temporarily
    temp_path = os.path.join(AUTO_REPORT_DIR, f"temp_{file.filename}")
    file.save(temp_path)
    
    # Get sender credentials from environment variables
    sender, pw = os.getenv("MAIL_USERNAME"), os.getenv("MAIL_PASSWORD")
    success_count = 0

    with open(temp_path, 'rb') as f:
        pdf_bytes = f.read()

    #Send the email to each recipient using a single SMTP session with timeout
    try:
        with smtplib.SMTP(os.getenv("MAIL_SERVER"), int(os.getenv("MAIL_PORT")), timeout=15) as s:
            s.starttls()
            s.login(sender, pw)
            for r in recipients:
                try:
                    msg = MIMEMultipart()
                    msg['From'] = f"VibeID Reports <{sender}>"
                    msg['To'] = r
                    msg['Subject'] = f"Manual Attendance Report - {datetime.now().strftime('%Y-%m-%d')}"
                    msg.attach(MIMEText("Please find the requested attendance report attached.", 'plain'))

                    part = MIMEBase('application', 'pdf')
                    part.set_payload(pdf_bytes)
                    encoders.encode_base64(part)
                    part.add_header('Content-Disposition', f'attachment; filename="{file.filename}"')
                    msg.attach(part)

                    s.sendmail(sender, r, msg.as_string())
                    success_count += 1
                except Exception as e:
                    print(f"Error sending email to {r}: {e}")
    except Exception as e:
        print(f"SMTP connection error: {e}")

    # Remove the temporary file
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Check if the email was sent successfully
    if success_count > 0:
        _audit(
            "REPORT_EMAIL_SENT",
            f"Sent report email to {success_count} recipient(s)",
            status="SUCCESS",
            category="REPORT",
            message=f"Filename: {file.filename}",
            details={"recipients": recipients, "success_count": success_count}
        )
        return jsonify({"success": True, "message": f"Report sent to {success_count} recipients"})
    _audit(
        "REPORT_EMAIL_FAILED",
        "Failed to send report email",
        status="FAILED",
        category="REPORT",
        message=f"Filename: {file.filename}",
        details={"recipients": recipients}
    )
    return jsonify({"success": False, "message": "Failed to send emails"})

#employee attendance report for a selected date range
@bp.route('/get_range_reports')
def get_range_reports():             #get employee attendance report for a selected date range
    auth, err = get_request_auth()
    if err:
        return err
    perm_err = check_api_permission(auth, 'range_reports')
    if perm_err:
        return perm_err
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    if not start_date or not end_date:
        return jsonify({"success": False, "message": "start_date and end_date required"})
        
    try:  #parse the start and end dates and calculate the number of days between them
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        delta = end_dt - start_dt
        all_dates = [(start_dt + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(delta.days + 1)]
        all_dates.sort()
    except Exception as e:
        return jsonify({"success": False, "message": f"Invalid date format: {e}"})

#Get employee data from MongoDB (with SQLite fallback)
    if auth["is_superadmin"]:
        company = (request.args.get('school_college') or request.args.get('company') or '').strip()
        if company.lower() in ["all", "all organizations", "all companies", "all companies (combined)", "none"]:
            company = ""
    else:
        company = auth["school_college"]
    include_inactive = request.args.get('include_inactive', 'false').lower() in ('1', 'true', 'yes')
    employees = {}
    if registered_faces_col is not None:
        query = {}
        if company:
            query["school_college"] = re.compile(f"^{re.escape(company)}$", re.IGNORECASE)
        if not include_inactive:
            query["is_active"] = 1
        docs = list(registered_faces_col.find(query))
        employees = {
            d.get("name", "").strip(): {
                "reg_date": d.get("registration_date", ""),
                "group_name": d.get("group_name", "Default") or "Default",
                "is_active": d.get("is_active", 1),
                "leave_date": d.get("leave_date"),
                "school_college": d.get("school_college", "") or "",
                "ecn_code": d.get("ecn_code", "") or "",
                "emp_id": d.get("emp_id")
            }
            for d in docs if d.get("name")
        }
    all_groups = {g['group_name']: g for g in groups_col.find()} if groups_col is not None else {}
    names = list(employees.keys())
    
    existing_docs = {d['date']: d for d in attendance_col.find({"date": {"$gte": start_date, "$lte": end_date}})} if attendance_col is not None else {}
    holidays = {h['date']: h for h in holidays_col.find({"date": {"$gte": start_date, "$lte": end_date}})} if holidays_col is not None else {}

# Build the attendance records for each employee by iterating over all dates
    records = {}
    for name in names:
        clean_n = name.strip()
        emp_data = employees.get(clean_n, {})
        reg_date = emp_data.get('reg_date')
        emp_group = emp_data.get('group_name', 'Default')
        is_active = emp_data.get('is_active', 1)
        leave_date = emp_data.get('leave_date')
        group_rules = all_groups.get(emp_group) or all_groups.get('Default')
        
        # Get expected work hours for the employee from their group rules
        from core.time_utils import to_sec, parse_expected_hours
        expected_sec_per_day = parse_expected_hours(group_rules.get("expected_hours", 8)) * 3600 if group_rules else 8 * 3600
        
        # If disabled and left before the start of this report range, don't show them at all
        if not is_active and leave_date and leave_date < start_date:
            continue

#Initialize the attendance records for the current employee
        records[clean_n] = {
            "name": clean_n, 
            "history": {}, 
            "expected_sec_per_day": expected_sec_per_day, 
            "reg_date": reg_date,
            "school_college": emp_data.get("school_college", ""),
            "group_name": emp_group,
            "ecn_code": emp_data.get("ecn_code", "")
        }

#Process every date for each employee
        for date_str in all_dates:
            if reg_date and date_str < reg_date:
                records[clean_n]["history"][date_str] = {
                    "status_type": "Not Registered",
                    "IN": "-", "OUT": "-", "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                    "time_short": "", "missing_info": ""
                }
                continue

            if not is_active and leave_date and date_str >= leave_date:
                records[clean_n]["history"][date_str] = {
                    "status_type": "Disabled",
                    "IN": "-", "OUT": "-", "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                    "time_short": "", "missing_info": ""
                }
                continue

#Find the employee's attendance
            doc = existing_docs.get(date_str)    
            att_data = None
            if doc:
                day_att = doc.get("attendance", {}) or {}
                r_emp_id = str(emp_data.get("emp_id")).strip() if emp_data.get("emp_id") is not None else ""
                att_data = (day_att.get(r_emp_id) if r_emp_id else None) or day_att.get(clean_n) or day_att.get(clean_n + " ")
                

                # Determine which group rules apply to the date
            today_str = datetime.now().strftime('%Y-%m-%d')
            date_rules = None
            if date_str < today_str and att_data and "group_rules" in att_data:
                date_rules = att_data.get("group_rules")
                if date_rules and "_id" in date_rules:
                    date_rules = {k: v for k, v in date_rules.items() if k != "_id"}
            
            if not date_rules:
                date_rules = group_rules

            #Calculate attendance when a record exists
            if att_data:
                enhanced = get_enhanced_record(clean_n, date_str, att_data, group_rules=date_rules, is_holiday=bool(holidays.get(date_str)))
                status = enhanced.get("status_type", "Absent")
                in_time = enhanced.get("IN", "-")
                out_time = enhanced.get("OUT", "-")
                lunch_in = enhanced.get("LUNCH_IN", "-")
                lunch_out = enhanced.get("LUNCH_OUT", "-")
                total_work = enhanced.get("total_work", "00:00:00")
                time_short = enhanced.get("time_short", "")
                missing_info = enhanced.get("missing_info", "")

                #Assign a status when attendance is missing
            else:
                dt = datetime.strptime(date_str, '%Y-%m-%d')
                is_sunday = dt.weekday() == 6
                is_holiday = holidays.get(date_str)
                
                if is_holiday: status = "Holiday"
                elif is_sunday: status = "Sunday"
                else: status = "Absent"
                
                in_time, out_time, lunch_in, lunch_out, total_work = "-", "-", "-", "-", "00:00:00"
                time_short, missing_info = "", ""
                
                #Store the daily result
            records[clean_n]["history"][date_str] = {
                "status_type": status,
                "IN": in_time,
                "OUT": out_time,
                "LUNCH_IN": lunch_in,
                "LUNCH_OUT": lunch_out,
                "total_work": total_work,
                "time_short": time_short,
                "missing_info": missing_info
            }
            
    return jsonify({"success": True, "dates": all_dates, "records": records})

# ------------------------------------------------------------------------------
# SUPERADMIN MULTIPLE ADMIN MANAGEMENT
# ------------------------------------------------------------------------------
@bp.route('/api/superadmin/create-admin', methods=['POST'])
def api_create_admin():
    try:
        data = request.json or {}
        username = (data.get('username') or '').strip().lower()
        password = (data.get('password') or '').strip()
        name = (data.get('name') or '').strip() or username.title()
        school_college = (data.get('school_college') or '').strip()
        role = (data.get('role') or 'admin').strip().lower()
        email = (data.get('email') or '').strip()

        if not username or not password or not school_college:
            return jsonify({"success": False, "message": "Username, password, and Company name are required."}), 400

        if len(password) < 6:
            return jsonify({"success": False, "message": "Password must be at least 6 characters long."}), 400

        if users_col is not None:
            existing = users_col.find_one({"username": username})
            if existing:
                return jsonify({"success": False, "message": f"Administrator with username '{username}' already exists."}), 400

            api_key = generate_company_key(school_college)
            new_admin = {
                "username": username,
                "password_hash": generate_password_hash(password),
                "name": name,
                "role": role,
                "school_college": school_college,
                "email": email,
                "status": "active",
                "api_key": api_key,
                "created_at": datetime.now()
            }
            users_col.insert_one(new_admin)

            # Automatically initialize isolated Default shift group for this organization
            if groups_col is not None and school_college:
                groups_col.insert_one({
                    "group_name": "Default",
                    "shift_in": "09:00",
                    "lunch_in": "13:00",
                    "lunch_out": "13:45",
                    "shift_out": "18:00",
                    "expected_hours": "08:15:00",
                    "ecn_code": "",
                    "school_college": school_college
                })

            return jsonify({
                "success": True,
                "message": f"Administrator '{username}' created successfully for '{school_college}'!",
                "admin": {
                    "username": username,
                    "name": name,
                    "role": role,
                    "school_college": school_college,
                    "email": email,
                    "status": "active",
                    "api_key": api_key
                }
            })
        return jsonify({"success": False, "message": "Database collection unavailable"}), 500
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@bp.route('/api/superadmin/admins', methods=['GET'])
def api_list_admins():
    try:
        admins = []
        if users_col is not None:
            cursor = users_col.find({}, projection={"password_hash": 0})
            user_list = list(cursor) if hasattr(cursor, '__iter__') else []

            # Map company employee counts
            company_counts = {}
            if registered_faces_col is not None:
                try:
                    for emp in registered_faces_col.find({}, {"school_college": 1, "is_active": 1}):
                        s = (emp.get("school_college") or "").strip().lower()
                        if s:
                            company_counts[s] = company_counts.get(s, 0) + 1
                except: pass

            for u in user_list:
                company = (u.get("school_college") or "").strip()
                emp_count = company_counts.get(company.lower(), 0) if company else 0
                admins.append({
                    "id": u.get("id"),
                    "username": u.get("username"),
                    "name": u.get("name") or u.get("username"),
                    "role": u.get("role", "admin"),
                    "school_college": company or ("All Organizations" if u.get("role") == "superadmin" else "Unassigned"),
                    "email": u.get("email", ""),
                    "status": u.get("status", "active"),
                    "api_key": u.get("api_key", ""),
                    "allowed_apis": u.get("allowed_apis", "*"),
                    "created_at": u.get("created_at", ""),
                    "employee_count": emp_count
                })

        return jsonify({"success": True, "admins": admins})
    except Exception as e:
        return jsonify({"success": False, "message": str(e), "admins": []}), 500


@bp.route('/api/superadmin/regenerate-key', methods=['POST'])
def api_regenerate_key():
    auth, err = get_request_auth()
    if err:
        return err
    data = request.json or {}
    target_username = (data.get('username') or '').strip().lower()
    target_company = (data.get('school_college') or '').strip()

    if not auth["is_superadmin"]:
        # Company admin can only regenerate their own company's key
        target_username = auth["username"]

    user = None
    if target_username and users_col is not None:
        user = users_col.find_one({"username": target_username})
    elif target_company and users_col is not None:
        user = users_col.find_one({"school_college": target_company})

    if not user:
        return jsonify({"success": False, "message": "Company/Administrator account not found"}), 404

    company_for_key = user.get("school_college") or user.get("username") or "corp"
    new_key = generate_company_key(company_for_key)

    if users_col is not None:
        users_col.update_one({"username": user["username"]}, {"$set": {"api_key": new_key, "api_key_created_at": datetime.now()}})

    return jsonify({
        "success": True,
        "message": f"New API Key generated successfully for {user.get('school_college') or user['username']}!",
        "api_key": new_key,
        "username": user["username"],
        "school_college": user.get("school_college", "")
    })


@bp.route('/api/superadmin/update-permissions', methods=['POST'])
def api_update_permissions():
    auth, err = get_request_auth()
    if err:
        return err
    if not auth["is_superadmin"]:
        return jsonify({"success": False, "message": "Only SuperAdmin can manage API permissions."}), 403

    data = request.json or {}
    username = (data.get('username') or '').strip().lower()
    allowed_apis = data.get('allowed_apis', [])
    if isinstance(allowed_apis, (list, tuple)):
        allowed_str = ','.join([str(s).strip() for s in allowed_apis if str(s).strip()])
    else:
        allowed_str = str(allowed_apis).strip()

    if not allowed_str:
        allowed_str = 'none'

    if users_col is not None:
        user = users_col.find_one({"username": username})
        if not user:
            return jsonify({"success": False, "message": f"Administrator '{username}' not found."}), 404

        users_col.update_one({"username": username}, {"$set": {"allowed_apis": allowed_str}})
        return jsonify({
            "success": True,
            "message": f"API permissions updated successfully for {user.get('school_college') or username}!",
            "username": username,
            "allowed_apis": [s.strip() for s in allowed_str.split(",") if s.strip()]
        })
    return jsonify({"success": False, "message": "Database not initialized"}), 500


@bp.route('/api/company/credentials', methods=['GET'])
def api_company_credentials():
    auth, err = get_request_auth()
    if err:
        return err

    host = request.host
    base_url = f"http://{host}"
    api_key = auth["api_key"]
    company = auth["school_college"] or "All Organizations"
    today_str = datetime.now().strftime("%Y-%m-%d")

    return jsonify({
        "success": True,
        "company": company,
        "role": auth["role"],
        "api_key": api_key,
        "allowed_apis": auth.get("allowed_apis", ["*"]),
        "header_auth_name": "X-API-Key",
        "bearer_auth": f"Bearer {api_key}",
        "endpoints": {
            "daily_reports": f"{base_url}/get_reports?date={today_str}",
            "range_reports": f"{base_url}/get_range_reports?start_date={datetime.now().strftime('%Y-%m-01')}&end_date={today_str}",
            "employees": f"{base_url}/api/employees",
            "groups": f"{base_url}/api/groups"
        },
        "curl_example": f'curl -H "X-API-Key: {api_key}" "{base_url}/get_reports?date={today_str}"'
    })


@bp.route('/api/superadmin/update-admin', methods=['POST'])
def api_update_admin():
    try:
        data = request.json or {}
        username = (data.get('username') or '').strip().lower()
        if not username:
            return jsonify({"success": False, "message": "Username is required."}), 400

        if users_col is not None:
            existing = users_col.find_one({"username": username})
            if not existing:
                return jsonify({"success": False, "message": f"Administrator '{username}' not found."}), 404

            update_fields = {}
            if 'name' in data and data['name'].strip():
                update_fields['name'] = data['name'].strip()
            if 'school_college' in data:
                update_fields['school_college'] = data['school_college'].strip()
            if 'status' in data:
                update_fields['status'] = data['status'].strip().lower()
            if 'role' in data and data['role'].strip():
                update_fields['role'] = data['role'].strip().lower()
            if 'email' in data:
                update_fields['email'] = data['email'].strip()
            if 'password' in data and data['password']:
                if len(data['password'].strip()) < 6:
                    return jsonify({"success": False, "message": "Password must be at least 6 characters long."}), 400
                update_fields['password_hash'] = generate_password_hash(data['password'].strip())

            if update_fields:
                users_col.update_one({"username": username}, {"$set": update_fields})

            # Sync company changes if school_college was updated
            old_company = existing.get("school_college", "")
            new_company = update_fields.get("school_college")
            if new_company and old_company and old_company != new_company:
                if registered_faces_col is not None:
                    try:
                        registered_faces_col.update_many({"school_college": old_company}, {"$set": {"school_college": new_company}})
                    except: pass

            _audit(
                "ADMIN_UPDATED",
                f"Updated administrator '{username}'",
                status="SUCCESS",
                category="ADMIN",
                actor_username=username,
                branch=update_fields.get("school_college") or existing.get("school_college", ""),
                message=f"Updated admin account {username}",
                details={"updated_fields": sorted(update_fields.keys())}
            )
            return jsonify({"success": True, "message": f"Administrator '{username}' updated successfully!"})
        return jsonify({"success": False, "message": "Database collection unavailable"}), 500
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@bp.route('/api/superadmin/delete-admin', methods=['POST'])
def api_delete_admin():
    try:
        data = request.json or {}
        username = (data.get('username') or '').strip().lower()
        if not username:
            return jsonify({"success": False, "message": "Username is required."}), 400

        if username == 'superadmin':
            return jsonify({"success": False, "message": "Root Super Administrator account cannot be deleted."}), 400

        if users_col is not None:
            existing = users_col.find_one({"username": username})
            if not existing:
                return jsonify({"success": False, "message": f"Administrator '{username}' not found."}), 404

            users_col.delete_one({"username": username})
            _audit(
                "ADMIN_DELETED",
                f"Deleted administrator '{username}'",
                status="SUCCESS",
                category="ADMIN",
                actor_username=username,
                branch=existing.get("school_college", ""),
                message=f"Deleted admin account {username}"
            )
            return jsonify({"success": True, "message": f"Administrator '{username}' deleted successfully!"})
        return jsonify({"success": False, "message": "Database collection unavailable"}), 500
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

# ------------------------------------------------------------------------------
# SINGLE ADMIN SETTINGS: PROFILE, CHANGE PASSWORD & EDIT COMPANY DETAILS
# ------------------------------------------------------------------------------
PASSWORD_RESET_OTPS = {}

@bp.route('/api/admin/profile', methods=['GET'])
def api_admin_profile():
    try:
        auth, err = get_request_auth()
        if not err and auth:
            u_name = auth["username"]
        else:
            u_name = (request.args.get('username') or request.headers.get('X-Admin-User') or 'admin').strip().lower()

        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": u_name}) or users_col.find_one({"username": "admin"})
        if admin_doc:
            return jsonify({
                "success": True,
                "profile": {
                    "username": admin_doc.get("username", u_name),
                    "name": admin_doc.get("name", "Administrator"),
                    "school_college": admin_doc.get("school_college", ""),
                    "email": admin_doc.get("email", ""),
                    "role": admin_doc.get("role", "admin"),
                    "status": admin_doc.get("status", "active"),
                    "api_key": admin_doc.get("api_key", "")
                }
            })
        return jsonify({
            "success": True,
            "profile": {
                "username": "admin",
                "name": "Rajesh Kumar",
                "school_college": "Oxford University",
                "email": "",
                "role": "admin",
                "status": "active"
            }
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@bp.route('/api/admin/change-password', methods=['POST'])
def api_admin_change_password():
    try:
        data = request.json or {}
        current_pw = data.get('current_password', '').strip()
        new_pw = data.get('new_password', '').strip()
        
        if not current_pw or not new_pw:
            return jsonify({"success": False, "message": "Current and new password are required"}), 400
        
        if len(new_pw) < 4:
            return jsonify({"success": False, "message": "New password must be at least 4 characters long"}), 400
        
        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": "admin_123"}) or users_col.find_one({"username": "admin"})
        
        valid = False
        if admin_doc and admin_doc.get("password_hash"):
            valid = check_password_hash(admin_doc["password_hash"], current_pw)
        if not valid and current_pw == 'admin123':
            valid = True
            
        if not valid:
            return jsonify({"success": False, "message": "Current password does not match"}), 400
        
        new_hash = generate_password_hash(new_pw)
        if users_col is not None and admin_doc:
            users_col.update_one({"id": admin_doc["id"]}, {"$set": {"password_hash": new_hash}})
        elif users_col is not None:
            users_col.insert_one({
                "username": "admin",
                "name": "Rajesh Kumar",
                "school_college": "Oxford University",
                "password_hash": new_hash,
                "role": "admin"
            })
            
        _audit(
            "PASSWORD_CHANGED",
            "Admin password updated",
            status="SUCCESS",
            category="AUTH",
            actor_username=admin_doc.get("username", "admin") if admin_doc else "admin",
            message="Password changed successfully"
        )
        return jsonify({"success": True, "message": "Password changed successfully!"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@bp.route('/api/admin/update-company', methods=['POST'])
def api_admin_update_company():
    try:
        data = request.json or {}
        new_company = data.get('school_college', '').strip()
        new_name = data.get('name', '').strip()
        new_email = data.get('email', '').strip()
        
        if not new_company:
            return jsonify({"success": False, "message": "Company name is required"}), 400
            
        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": "admin_123"}) or users_col.find_one({"username": "admin"})
            
        old_company = admin_doc.get("school_college", "") if admin_doc else ""
        admin_id = admin_doc["id"] if admin_doc else 2
        
        update_data = {
            "school_college": new_company,
            "email": new_email
        }
        if new_name:
            update_data["name"] = new_name
            
        if users_col is not None and admin_doc:
            users_col.update_one({"id": admin_id}, {"$set": update_data})
        elif users_col is not None:
            users_col.insert_one({
                "username": "admin",
                "name": new_name or "Admin",
                "school_college": new_company,
                "email": new_email,
                "password_hash": generate_password_hash("admin123"),
                "role": "admin"
            })
            
        # Cascade company update to employees and groups
        if old_company and old_company != new_company:
            if registered_faces_col is not None:
                try:
                    registered_faces_col.update_many({"school_college": old_company}, {"$set": {"school_college": new_company}})
                except Exception as ex:
                    print("Error syncing employees school_college:", ex)
            if groups_col is not None:
                try:
                    groups_col.update_many({"school_college": old_company}, {"$set": {"school_college": new_company}})
                except Exception as ex:
                    print("Error syncing groups school_college:", ex)
                    
        _audit(
            "COMPANY_UPDATED",
            f"Updated company details to '{new_company}'",
            status="SUCCESS",
            category="ADMIN",
            actor_username=admin_doc.get("username", "admin") if admin_doc else "admin",
            branch=new_company,
            message=f"Company changed from '{old_company}' to '{new_company}'",
            details={"old_company": old_company, "new_company": new_company, "email": new_email}
        )
        return jsonify({
            "success": True,
            "message": "Company details updated successfully!",
            "user": {
                "username": "admin",
                "name": new_name or (admin_doc.get("name", "Rajesh Kumar") if admin_doc else "Rajesh Kumar"),
                "school_college": new_company,
                "email": new_email,
                "role": "admin",
                "status": "active"
            }
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

# ------------------------------------------------------------------------------
# FORGOT PASSWORD: OTP EMAIL DISPATCH & PASSWORD RESET
# ------------------------------------------------------------------------------
@bp.route('/api/auth/forgot-password', methods=['POST'])
def api_auth_forgot_password():
    try:
        import random
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText

        data = request.json or {}
        req_email = (data.get('email') or '').strip().lower()
        
        # Look up admin user
        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": "admin_123"}) or users_col.find_one({"username": "admin"})
            
        saved_email = (admin_doc.get("email") or '').strip().lower() if admin_doc else ""
        
        if not saved_email:
            return jsonify({
                "success": False, 
                "message": "No recovery email has been configured for Admin. Please log in and set an email in Settings first."
            }), 400
            
        if req_email and req_email != saved_email:
            return jsonify({
                "success": False, 
                "message": "The entered email does not match the registered admin recovery email."
            }), 400

        # Generate 6-digit OTP
        otp = str(random.randint(100000, 999999))
        PASSWORD_RESET_OTPS[saved_email] = {
            "otp": otp,
            "expires_at": time.time() + 900  # 15 mins
        }
        print(f"[AUTH] Generated password reset OTP for {saved_email}: {otp}", flush=True)

        # Send email via SMTP
        sender = os.getenv("MAIL_USERNAME")
        pw = os.getenv("MAIL_PASSWORD")
        server = os.getenv("MAIL_SERVER", "smtp.gmail.com")
        port = int(os.getenv("MAIL_PORT", 587))
        
        email_sent = False
        if sender and pw:
            try:
                msg = MIMEMultipart()
                msg['From'] = f"VibeID Security <{sender}>"
                msg['To'] = saved_email
                msg['Subject'] = f"VibeID Admin - Password Reset Code: {otp}"
                
                body = f"""Hello {admin_doc.get('name', 'Admin')},

You requested to reset your password for the VibeID Biometric System.

Your 6-digit password reset verification code is:
{otp}

This verification code will expire in 15 minutes.
If you did not request this password reset, please ignore this email.

Best regards,
VibeID Security Team
"""
                msg.attach(MIMEText(body, 'plain'))
                with smtplib.SMTP(server, port) as s:
                    s.starttls()
                    s.login(sender, pw)
                    s.sendmail(sender, saved_email, msg.as_string())
                email_sent = True
            except Exception as mail_err:
                print(f"[MAIL ERROR] Failed to send OTP: {mail_err}")
                
        # Mask the email for user privacy, e.g. a***n@domain.com
        parts = saved_email.split('@')
        masked = (parts[0][:1] + '***' + parts[0][-1:] + '@' + parts[1]) if len(parts) == 2 and len(parts[0]) > 2 else saved_email

        resp = {
            "success": True,
            "message": f"Verification code sent to {masked}",
            "email": saved_email
        }
        if not email_sent:
            # Fallback for offline or SMTP failure so admin is not locked out
            resp["dev_code"] = otp
            resp["message"] = f"Verification code generated: {otp} (SMTP offline or misconfigured)"

        return jsonify(resp)

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@bp.route('/api/auth/verify-otp', methods=['POST'])
def api_auth_verify_otp():
    try:
        data = request.json or {}
        req_email = (data.get('email') or '').strip().lower()
        req_otp = (data.get('otp') or '').strip()

        if not req_otp:
            return jsonify({"success": False, "message": "Verification code is required."}), 400

        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": "admin_123"}) or users_col.find_one({"username": "admin"})

        saved_email = (admin_doc.get("email") or '').strip().lower() if admin_doc else ""
        lookup_key = req_email if req_email in PASSWORD_RESET_OTPS else saved_email

        entry = PASSWORD_RESET_OTPS.get(lookup_key)
        if not entry:
            return jsonify({"success": False, "message": "No active verification request found. Please request a new code."}), 400

        if time.time() > entry.get("expires_at", 0):
            PASSWORD_RESET_OTPS.pop(lookup_key, None)
            return jsonify({"success": False, "message": "Verification code has expired. Please request a new one."}), 400

        if entry.get("otp") != req_otp:
            return jsonify({"success": False, "message": "Invalid verification code. Please check and try again."}), 400

        entry["verified"] = True
        return jsonify({"success": True, "message": "Verification code verified successfully!"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@bp.route('/api/auth/reset-password', methods=['POST'])
def api_auth_reset_password():
    try:
        data = request.json or {}
        req_email = (data.get('email') or '').strip().lower()
        req_otp = (data.get('otp') or '').strip()
        new_password = (data.get('new_password') or '').strip()

        if not req_otp or not new_password:
            return jsonify({"success": False, "message": "Verification code and new password are required."}), 400

        if len(new_password) < 4:
            return jsonify({"success": False, "message": "New password must be at least 4 characters long."}), 400

        # Look up admin
        admin_doc = None
        if users_col is not None:
            admin_doc = users_col.find_one({"username": "admin_123"}) or users_col.find_one({"username": "admin"})

        saved_email = (admin_doc.get("email") or '').strip().lower() if admin_doc else ""
        lookup_key = req_email if req_email in PASSWORD_RESET_OTPS else saved_email

        entry = PASSWORD_RESET_OTPS.get(lookup_key)
        if not entry:
            return jsonify({"success": False, "message": "No active reset request found. Please request a new code."}), 400

        if time.time() > entry.get("expires_at", 0):
            PASSWORD_RESET_OTPS.pop(lookup_key, None)
            return jsonify({"success": False, "message": "Verification code has expired. Please request a new one."}), 400

        if entry.get("otp") != req_otp:
            return jsonify({"success": False, "message": "Invalid verification code. Please check and try again."}), 400

        # Update password
        new_hash = generate_password_hash(new_password)
        if users_col is not None and admin_doc:
            users_col.update_one({"id": admin_doc["id"]}, {"$set": {"password_hash": new_hash}})
        elif users_col is not None:
            users_col.insert_one({
                "username": "admin",
                "name": "Rajesh Kumar",
                "school_college": "Oxford University",
                "password_hash": new_hash,
                "role": "admin"
            })

        # Clear used OTP
        PASSWORD_RESET_OTPS.pop(lookup_key, None)

        return jsonify({"success": True, "message": "Password reset successfully! You can now log in with your new password."})

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500



import os
import json
import sqlite3
import smtplib
import requests
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from fpdf import FPDF
from core.config import BASE_DIR, DB_PATH, AUTO_REPORT_DIR, DATA_DIR
from core.database import attendance_col, recipients_col, registered_faces_col, holidays_col
from core.time_utils import calculate_work_duration, format_sec

def _get_employees_meta():
    if registered_faces_col is not None:
        try:
            return {
                doc.get("name", "").strip(): (
                    doc.get("registration_date"),
                    doc.get("is_active", 1),
                    doc.get("leave_date")
                )
                for doc in registered_faces_col.find() if doc.get("name")
            }
        except Exception:
            pass
    if os.path.exists(DB_PATH):
        conn = None
        try:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            emps = {r[0].strip(): (r[1], r[2] if len(r)>2 else 1, r[3] if len(r)>3 else None) for r in conn.execute("SELECT name, registration_date, is_active, leave_date FROM registered_faces")}
            return emps
        except Exception:
            pass
        finally:
            if conn:
                conn.close()
    return {}



#sends attendance punch data to a live server using a secure API, handling network failures by saving failed attempts locally
def sync_test(name, mode, time, date, total_work, status_type, image_base64=None, filename=None):
    live_base = os.getenv("LIVE_SYNC_URL", "https://mega4dx.megascale.co.in/backend/api/attendance")
    secret = os.getenv("LIVE_SYNC_SECRET", "LOCAL_TEST_KEY")
    url = f"{live_base}/sync-scan"
    payload = {
        "secret": secret,
        "name": name, "mode": mode, "time": time, 
        "date": date, "total_work": total_work, "status_type": status_type,
        "imageBase64": image_base64, "filename": filename
    }
    try:
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code != 200:
            print(f"Live server sync returned status {response.status_code}: {response.text}")
            _save_failed_sync(payload)
        else:
            print("Live server sync successful!")
    except Exception as e:
        print("Live sync connection error during face recognition scan:", e)
        _save_failed_sync(payload)

#Saves failed sync attempts to a local JSON file for later retry
def _save_failed_sync(payload):
    failed_file = os.path.join(DATA_DIR, ".failed_syncs.json")
    try:
        queue = []
        if os.path.exists(failed_file):
            try:
                with open(failed_file, 'r', encoding='utf-8') as f:
                    queue = json.load(f)
                if not isinstance(queue, list):
                    queue = []
            except Exception:
                queue = []
        queue.append(payload)
        with open(failed_file, 'w', encoding='utf-8') as f:
            json.dump(queue, f, indent=2)
    except Exception as e:
        print(f"Failed to save failed sync payload: {e}")

#attempts to resend any previously failed attendance syncs to the live server, cleaning up the local cache upon success
def process_failed_syncs():
    # Deprecated mega4dx live sync disabled - PocketStore uses pocketstore_sync.py
    pass

#A custom PDF class that extends FPDF to generate professional-looking daily attendance reports
class AttendancePDF(FPDF):
    def header(self):
        self.set_text_color(79, 70, 229); self.set_font('helvetica', 'B', 22)
        self.cell(0, 15, 'DAILY ATTENDANCE SUMMARY', new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(100, 100, 100); self.set_font('helvetica', '', 9)
        self.cell(0, 5, f"DATE: {self.date_str}", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 5, f"Total: {self.total_count} | Generated: {datetime.now().strftime('%H:%M')}", new_x="LMARGIN", new_y="NEXT")
        self.ln(5)

#Creates a professional PDF report, merging duplicate employee names and calculating attendance statistics
def generate_pdf_report_backend(date_str, attendance_data):
    # PRE-CLEAN AND MERGE NAMES (Handle trailing spaces)
    merged_data = {}
    for raw_name, record in attendance_data.items():
        name = raw_name.strip()
        if name not in merged_data:
            merged_data[name] = record
        else:
            # Merge history and summary fields from duplicate names
            existing = merged_data[name]
            existing['history'] = sorted(existing.get('history', []) + record.get('history', []), key=lambda x: x['time'])
            for f in ['IN', 'LUNCH_IN', 'LUNCH_OUT', 'OUT']:
                val = record.get(f)
                if val and val != '--:--:--':
                    if not existing.get(f) or existing[f] == '--:--:--': existing[f] = val
                    elif f in ['IN', 'LUNCH_IN']: existing[f] = min(existing[f], val)
                    else: existing[f] = max(existing[f], val)
            # Re-calculate status for the merged record
            w, s, m, _st, _ts = calculate_work_duration(existing['history'], existing, date_str)
            existing.update({"total_work": format_sec(w), "total_work_live": format_sec(w), "status_type": s})

    attendance_data = merged_data
    pdf = AttendancePDF(); pdf.date_str, pdf.total_count = date_str, len(attendance_data)
    pdf.add_page()
    
    #Count various attendance statuses
    p, l, o, a, early_exit, overtime, extra_lunch = 0, 0, 0, 0, 0, 0, 0
    for name, d in attendance_data.items():
        s = d.get('status_type', 'Absent')
        if s == '-':
            continue
        if s == 'Absent': a += 1
        else:
            p += 1
            if s == 'Shift Done' or (d.get('OUT') and d['OUT'] != '--:--:--'): o += 1
            if s == 'On Lunch' or (d.get('LUNCH_IN') and d['LUNCH_IN'] != '--:--:--' and d.get('LUNCH_OUT') == '--:--:--'): l += 1
            
            if s == 'Early Exit': early_exit += 1
            if s == 'Overtime': overtime += 1
            if "Extra Lunch" in d.get("missing_info", ""): extra_lunch += 1

    y_start = pdf.get_y()
    stats = [("PRESENT", p, (240, 253, 244), (5, 150, 105)), ("ON BREAK", l, (255, 251, 235), (217, 119, 6)), 
             ("CHECKED OUT", o, (239, 246, 255), (37, 99, 235)), ("ABSENT", a, (254, 242, 242), (225, 29, 72))]

    #Display attendance statistics in styled boxes
    for i, (label, val, bg, txt) in enumerate(stats):
        pdf.set_fill_color(*bg); pdf.rect(10 + (i*48), y_start, 43, 18, 'F')
        pdf.set_text_color(*txt); pdf.set_font('helvetica', 'B', 8)
        pdf.set_xy(10 + (i*48), y_start + 4); pdf.cell(43, 4, label, align='C')
        pdf.set_font('helvetica', 'B', 12); pdf.set_xy(10 + (i*48), y_start + 10); pdf.cell(43, 6, str(val), align='C')

    #Display additional statistics
    stats2 = [("OVERTIME", overtime, (239, 246, 255), (37, 99, 235)), 
              ("EARLY EXIT", early_exit, (255, 251, 235), (217, 119, 6)), 
              ("EXTRA LUNCH", extra_lunch, (253, 232, 250), (190, 24, 93))]

    #Display additional statistics in styled boxes
    for i, (label, val, bg, txt) in enumerate(stats2):
        pdf.set_fill_color(*bg); pdf.rect(10 + (i*48), y_start + 22, 43, 18, 'F')
        pdf.set_text_color(*txt); pdf.set_font('helvetica', 'B', 8)
        pdf.set_xy(10 + (i*48), y_start + 22 + 4); pdf.cell(43, 4, label, align='C')
        pdf.set_font('helvetica', 'B', 12); pdf.set_xy(10 + (i*48), y_start + 22 + 10); pdf.cell(43, 6, str(val), align='C')

    pdf.set_xy(11, y_start + 45); pdf.set_fill_color(79, 70, 229); pdf.set_text_color(255, 255, 255); pdf.set_font('helvetica', 'B', 8)
    cols = [('Employee', 40), ('Clock In', 25), ('Lunch In', 25), ('Lunch Out', 25), ('Clock Out', 25), ('Total', 20), ('Status', 28)]
    for head, width in cols: pdf.cell(width, 10, head, border=1, align='C', fill=True)
    pdf.ln()

    #Add each employee's attendance data to the table
    for name, d in attendance_data.items():
        status = d.get('status_type', 'Absent')
        f_c, t_c, is_b = (255, 255, 255), (50, 50, 50), False
        if status in ['Absent', 'Missing Punch']: f_c, t_c = (254, 242, 242), (225, 29, 72)
        elif status == '-': f_c, t_c = (240, 244, 248), (148, 163, 184)
        elif status == 'Overtime': f_c, t_c, is_b = (239, 246, 255), (37, 99, 235), True
        elif status in ['Half Day', 'Short Leave', 'Short Time', 'Late Arrival', 'Early Exit']: f_c, t_c = (255, 251, 235), (217, 119, 6)
        elif status in ['Present', 'Shift Done', 'Holiday']: t_c = (5, 150, 105)

        pdf.set_x(11)
        pdf.set_fill_color(*f_c); pdf.set_text_color(*t_c); pdf.set_font('helvetica', 'B' if is_b else '', 7)
        pdf.cell(40, 8, name, border=1, align='L', fill=True)
        pdf.cell(25, 8, d.get('IN', '-'), border=1, align='C', fill=True)
        pdf.cell(25, 8, d.get('LUNCH_IN', '-'), border=1, align='C', fill=True)
        pdf.cell(25, 8, d.get('LUNCH_OUT', '-'), border=1, align='C', fill=True)
        pdf.cell(25, 8, d.get('OUT', '-'), border=1, align='C', fill=True)
        pdf.cell(20, 8, d.get('total_work_live', d.get('total_work', '00:00:00')), border=1, align='C', fill=True)
        pdf.cell(28, 8, status, border=1, align='C', fill=True, new_x="LMARGIN", new_y="NEXT")

    path = os.path.join(AUTO_REPORT_DIR, f"Attendance_{date_str}.pdf")
    pdf.output(path); return path

#A simple email sending function to deliver the PDF report to the admin.
def send_daily_report_email(date_str, pdf_path):
    print(f">> [SYSTEM] Sending Report for {date_str}...")
    tracking = os.path.join(DATA_DIR, ".last_daily_report.json")
    sent_data = {}
    if os.path.exists(tracking):
        try:
            with open(tracking, 'r') as f: sent_data = json.load(f)
        except: pass

    #Check if the report has already been sent
    if sent_data.get(date_str):
        print(f">> [SYSTEM] Report for {date_str} already sent. Skipping.")
        return

    #Generate the PDF report if it doesn't exist
    if not os.path.exists(pdf_path) or not pdf_path:
        try:
            employees = _get_employees_meta()
            names = list(employees.keys())
            day_data = attendance_col.find_one({"date": date_str})
            att = day_data.get("attendance", {}) if day_data else {}
            is_holiday = bool(holidays_col.find_one({"date": date_str})) if holidays_col is not None else False
            
            # PRE-CLEAN THE ATTENDANCE DICTIONARY FOR MATCHING
            clean_att = {k.strip(): v for k, v in att.items()}
            
            recs = {}
            for clean_n in names:
                reg_date, is_active, leave_date = employees.get(clean_n, (None, 1, None))
                if reg_date and date_str < reg_date:
                    recs[clean_n] = {
                        "status_type": "-", "IN": "-", "OUT": "-",
                        "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                        "total_work_live": "00:00:00", "history": [], "reason": "Not Registered"
                    }
                    continue
                    
                if not is_active and leave_date:
                    try:
                        ld_dt = datetime.strptime(leave_date, '%Y-%m-%d')
                        dq_dt = datetime.strptime(date_str, '%Y-%m-%d')
                        if (dq_dt.year > ld_dt.year) or (dq_dt.year == ld_dt.year and dq_dt.month > ld_dt.month):
                            continue
                    except:
                        pass
                
                if not is_active and leave_date and date_str >= leave_date:
                    recs[clean_n] = {
                        "status_type": "Disabled", "IN": "-", "OUT": "-",
                        "LUNCH_IN": "-", "LUNCH_OUT": "-", "total_work": "00:00:00",
                        "total_work_live": "00:00:00", "history": [], "reason": "No longer with company"
                    }
                    continue
                    
                if clean_n in clean_att:
                    record = clean_att[clean_n]
                    hist = record.get('history', [])
                    w, s, m, _st, _ts = calculate_work_duration(hist, record, date_str, is_holiday=is_holiday)
                    recs[clean_n] = {**record, "total_work_live": format_sec(w), "status_type": s}
                else: recs[clean_n] = {"status_type": "Absent"}
            pdf_path = generate_pdf_report_backend(date_str, recs)
        except Exception as e:
            print(f"Error generating PDF: {e}")
            return

    #Get all email recipients from the database
    recs = [r['email'] for r in recipients_col.find()]
    if not recs: return
    sender, pw = os.getenv("MAIL_USERNAME"), os.getenv("MAIL_PASSWORD")

    with open(pdf_path, 'rb') as f:
        pdf_bytes = f.read()

    email_success = False
    try:
        with smtplib.SMTP(os.getenv("MAIL_SERVER"), int(os.getenv("MAIL_PORT")), timeout=15) as s:
            s.starttls(); s.login(sender, pw)
            for r in recs:
                try:
                    msg = MIMEMultipart(); msg['From'] = f"VibeID <{sender}>"; msg['To'] = r; msg['Subject'] = f"Attendance Report - {date_str}"
                    msg.attach(MIMEText(f"Attendance summary for {date_str} attached.", 'plain'))
                    part = MIMEBase('application', 'pdf'); part.set_payload(pdf_bytes); encoders.encode_base64(part)
                    part.add_header('Content-Disposition', f'attachment; filename="Attendance_{date_str}.pdf"'); msg.attach(part)
                    s.sendmail(sender, r, msg.as_string())
                    email_success = True
                except Exception as e:
                    print(f"Failed to send to {r}: {e}")
    except Exception as e:
        print(f"SMTP connection error while sending report: {e}")

    if email_success:
        sent_data[date_str] = True
        with open(tracking, 'w') as f: json.dump(sent_data, f)  #track the sent email
        print(f"[SYSTEM] Report for {date_str} successfully sent and logged.")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Build full attendance records dict for any date
# ─────────────────────────────────────────────────────────────────────────────
def _build_records_for_date(date_str):
    """Fetch + compute attendance records for date_str from DB."""
    try:
        employees = _get_employees_meta()

        #fetch attendance data for the specific date from the database
        day_data = attendance_col.find_one({"date": date_str})
        att = day_data.get("attendance", {}) if day_data else {}
        is_holiday = bool(holidays_col.find_one({"date": date_str})) if holidays_col is not None else False
        clean_att = {k.strip(): v for k, v in att.items()}

        #process and calculate attendance for each employee
        recs = {}
        for name, (reg_date, is_active, leave_date) in employees.items():
            if reg_date and date_str < reg_date:
                recs[name] = {"status_type": "-", "IN": "-", "OUT": "-",
                              "LUNCH_IN": "-", "LUNCH_OUT": "-",
                              "total_work": "00:00:00", "total_work_live": "00:00:00",
                              "history": [], "reason": "Not Registered"}
                continue
            
            if not is_active and leave_date:
                try:
                    from datetime import datetime
                    ld_dt = datetime.strptime(leave_date, '%Y-%m-%d')
                    dq_dt = datetime.strptime(date_str, '%Y-%m-%d')
                    if (dq_dt.year > ld_dt.year) or (dq_dt.year == ld_dt.year and dq_dt.month > ld_dt.month):
                        continue
                except:
                    pass

            if not is_active and leave_date and date_str >= leave_date:
                recs[name] = {"status_type": "Disabled", "IN": "-", "OUT": "-",
                              "LUNCH_IN": "-", "LUNCH_OUT": "-",
                              "total_work": "00:00:00", "total_work_live": "00:00:00",
                              "history": [], "reason": "No longer with company"}
                continue

            if name in clean_att:
                record = clean_att[name]
                w, s, _, _st, _ts = calculate_work_duration(record.get('history', []), record, date_str, is_holiday=is_holiday)
                recs[name] = {**record, "total_work_live": format_sec(w), "status_type": s}
            else:
                recs[name] = {"status_type": "Absent"}
        return recs
    except Exception as e:
        print(f">> [ERROR] _build_records_for_date({date_str}): {e}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Check if every active employee has clocked OUT for the day
# ─────────────────────────────────────────────────────────────────────────────
def all_clocked_out(date_str):
    """
    Returns True when every registered employee who clocked IN has also
    clocked OUT (absent / holiday / sunday employees are ignored).
    """
    try:
        day_data = attendance_col.find_one({"date": date_str})
        if not day_data:
            return False
        att = {k.strip(): v for k, v in day_data.get("attendance", {}).items()}
        if not att:
            return False

        employees = _get_employees_meta()

        #check if all active employees have clocked out for the day
        for name, (reg_date, is_active, leave_date) in employees.items():
            if reg_date and date_str < reg_date:
                continue  # Not yet registered on this date
            if not is_active and leave_date:
                try:
                    from datetime import datetime
                    ld_dt = datetime.strptime(leave_date, '%Y-%m-%d')
                    dq_dt = datetime.strptime(date_str, '%Y-%m-%d')
                    if (dq_dt.year > ld_dt.year) or (dq_dt.year == ld_dt.year and dq_dt.month > ld_dt.month):
                        continue
                except:
                    pass

            if not is_active and leave_date and date_str >= leave_date:
                continue  # Disabled/stopped
            record = att.get(name, {})
            in_t  = record.get('IN',  '')
            out_t = record.get('OUT', '')
            status = record.get('status_type', '')

            # Skip employees who are absent / holiday / sunday / not registered / remote / on leave
            if status in ('Absent', 'Holiday', 'Sunday', '-', 'Remote Work', 'Out of Office', 'On Leave'):
                continue

            # Clocked IN but no OUT yet → someone still inside
            if in_t and in_t not in ('', '-', '--:--:--'):
                if not out_t or out_t in ('', '-', '--:--:--'):
                    return False

        return True
    except Exception as e:
        print(f">> [ERROR] all_clocked_out({date_str}): {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCHEDULER FUNCTION  (called on startup + every 10 min)
# ─────────────────────────────────────────────────────────────────────────────
def check_and_send_daily_report():
    """
    Smart two-phase logic:

    PHASE 1 — YESTERDAY catch-up
        If yesterday's report was never sent (e.g. server was offline),
        send it immediately regardless of clock-out status.

    PHASE 2 — TODAY
        If all registered employees have clocked OUT → send today's report NOW.
        Safety net: if it's >= 23:00 and still not sent → send anyway.

    Safe to call repeatedly; a .json tracking file prevents duplicate sends.
    """

    #reads the last daily report json file
    try:
        tracking = os.path.join(DATA_DIR, ".last_daily_report.json")
        sent = {}
        if os.path.exists(tracking):
            try:
                with open(tracking, 'r') as f:
                    sent = json.load(f)
            except:
                sent = {}

        now       = datetime.now()
        today     = now.strftime("%Y-%m-%d")
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")

        # ── PHASE 1: Yesterday catch-up ──────────────────────────────────────
        if not sent.get(yesterday):
            print(f">> [CATCH-UP] Report for {yesterday} was not sent. Sending now...")
            send_daily_report_email(yesterday, "")  # empty path → auto-regenerate

        # ── PHASE 2: Today — send as soon as everyone clocks out ─────────────
        if not sent.get(today):
            if now.hour >= 18 and all_clocked_out(today):
                print(f">> [AUTO] All employees clocked out for {today}. Sending report immediately...")
                recs = _build_records_for_date(today)
                if recs:
                    path = generate_pdf_report_backend(today, recs)
                    send_daily_report_email(today, path)

            elif now.hour >= 23:
                # Safety net at 11 PM — send whatever we have
                print(f">> [AUTO] Late-night fallback report for {today} (some may still be inside)...")
                recs = _build_records_for_date(today)
                if recs:
                    path = generate_pdf_report_backend(today, recs)
                    send_daily_report_email(today, path)

    except Exception as e:
        print(f">> [ERROR] check_and_send_daily_report: {e}")

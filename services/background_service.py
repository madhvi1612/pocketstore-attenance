#This Python code is an attendance monitoring and automatic email notification service.

import os
import json
import time
import smtplib
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from core.config import BASE_DIR, DATA_DIR
from core.database import attendance_col, recipients_col, holidays_col
from core.time_utils import calculate_work_duration
from services.report_service import send_daily_report_email

#checks yesterday's attendance for missing scans and emails an alert or an all-clear report.
def check_and_send_missing_punches():
    try:
        tracking = os.path.join(DATA_DIR, ".last_missing_punch_report.json")     
        processed = {}
        if os.path.exists(tracking):
            with open(tracking, 'r') as f: processed = json.load(f)
        
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        if processed.get(yesterday): return

        #Retrieve attendance from the database
        day_data = attendance_col.find_one({"date": yesterday})
        if not day_data: return

        is_holiday = bool(holidays_col.find_one({"date": yesterday})) if holidays_col is not None else False
        
        # Check each employee's attendance
        disc = []
        for name, d in day_data.get("attendance", {}).items():
            hist = d.get('history', [])
            w_sec, s, m, _st, _ts = calculate_work_duration(hist, d, yesterday, is_holiday=is_holiday)
            iss = []
            in_t = d.get('IN')
            out_t = d.get('OUT')
            l_in = d.get('LUNCH_IN')
            l_out = d.get('LUNCH_OUT')
            

            # Detect missing clock-in and clock-out
            if in_t and in_t != '--:--:--':
                if not out_t or out_t == '--:--:--': iss.append("Missing Clock-OUT")
            elif out_t and out_t != '--:--:--':
                iss.append("Missing Clock-IN")
            
            # Detect missing lunch-in and lunch-out
            if in_t and in_t != '--:--:--' and out_t and out_t != '--:--:--':
                if (not l_in or l_in == '--:--:--') and (not l_out or l_out == '--:--:--') and w_sec > 18000: 
                    iss.append("NO LUNCH SCANS")
                elif (l_in and l_in != '--:--:--') and (not l_out or l_out == '--:--:--'): 
                    iss.append("Missing Lunch-OUT")
                elif (not l_in or l_in == '--:--:--') and (l_out and l_out != '--:--:--'): 
                    iss.append("Missing Lunch-IN")
            
            #Store the detected discrepancies
            if iss:
                disc.append({"name": name, "issues": " & ".join(iss), "details": f"IN:{d.get('IN','-')} | OUT:{d.get('OUT','-')}"})

        #Retrieve email recipients 
        recs = [r['email'] for r in recipients_col.find()]; sender, pw = os.getenv("MAIL_USERNAME"), os.getenv("MAIL_PASSWORD")
        if not recs: return
        
        #Generate the HTML email
        if not disc:
            html = f"<html><body style='background:#f8fafc;padding:20px;'><div style='max-width:550px;margin:auto;background:white;border-radius:20px;border:1px solid #e2e8f0;'><div style='background:#10b981;color:white;padding:30px;text-align:center;'><h2 style='margin:0;'>Attendance Compliance</h2><p>ALL CLEAR for {yesterday}</p></div><div style='padding:30px;text-align:center;color:#475569;'><p>Every employee scanned correctly yesterday!</p></div></div></body></html>"
        else:
            rows = "".join([f"<tr><td style='padding:15px;border-bottom:1px solid #eee;'><b>{i['name']}</b><div style='font-size:11px;color:#666;'>{i['details']}</div></td><td style='color:#c53030;font-weight:800;'>{i['issues'].upper()}</td></tr>" for i in disc])
            html = f"<html><body style='background:#f8fafc;padding:20px;'><div style='max-width:550px;margin:auto;background:white;border-radius:20px;overflow:hidden;border:1px solid #e2e8f0;'><div style='background:#1e293b;color:white;padding:30px;text-align:center;'><h2>Missing Scan Log</h2><p>Review required for {yesterday}</p></div><div style='padding:20px;'><table width='100%'>{rows}</table></div></div></body></html>"

        #Send the email to all recipients using a single SMTP session with timeout
        try:
            with smtplib.SMTP(os.getenv("MAIL_SERVER"), int(os.getenv("MAIL_PORT")), timeout=15) as s:
                s.starttls(); s.login(sender, pw)
                for r in recs:
                    try:
                        msg = MIMEMultipart(); msg['From'] = f"VibeID Compliance <{sender}>"; msg['To'] = r; msg['Subject'] = f"⚠️ Attendance Update - {yesterday}"
                        msg.attach(MIMEText(html, 'html'))
                        s.sendmail(sender, r, msg.as_string())
                    except Exception:
                        pass
        except Exception:
            pass
        
        processed[yesterday] = True
        with open(tracking, 'w') as f: json.dump(processed, f)
    except: pass

#Automatic correction of missing punches
def auto_fix_missing_punches_at_night():
    pass

#check whether the previous day's attendance report was missed when the application was offline.
def startup_catchup():
    """On startup, check if yesterday's reports were missed."""
    time.sleep(15) # Wait for DB
    print(">> [SYSTEM] Running Startup Catch-up Service...")
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    
    # 1. Check Full Report
    tracking_full = os.path.join(DATA_DIR, ".last_daily_report.json")
    sent_full = {}
    if os.path.exists(tracking_full):
        with open(tracking_full, 'r') as f: sent_full = json.load(f)
    if not sent_full.get(yesterday):
        print(f">> [CATCH-UP] Sending missed report for {yesterday}...")
        send_daily_report_email(yesterday, "") # Empty path forces regeneration

    # 2. Check Discrepancy Alert
    check_and_send_missing_punches()

    # 3. Sync PocketStore staff is_delete/is_active and ecn_code=emp_id on startup
    try:
        from services.pocketstore_sync import fetch_pocketstore_staff
        fetch_pocketstore_staff()
    except Exception as sync_err:
        print(f">> [CATCH-UP] Staff sync skipped: {sync_err}")

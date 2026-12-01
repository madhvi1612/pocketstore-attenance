# This code is part of your AI face-recognition attendance system's working-hours calculation module.
# Its purpose is to convert time values into seconds, interpret expected working hours,

from datetime import datetime
from core.database import holidays_col     #imported from your database module


#converts a time string into the total number of seconds
def to_sec(t):
    if not t: return 0
    try: p = t.split(':'); return int(p[0])*3600 + int(p[1])*60 + (int(p[2]) if len(p)==3 else 0)
    except: return 0

# it converts a number of seconds into a formatted time string.
def format_sec(s):
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

# converts an expected-working-hours value into a floating-point number representing hours.
def parse_expected_hours(expected_val):
    if not expected_val:
        return 8.0
    if isinstance(expected_val, (int, float)):
        return float(expected_val)
    if isinstance(expected_val, str):
        if ":" in expected_val:
            parts = expected_val.split(":")
            try:
                if len(parts) >= 2:
                    h, m = int(parts[0]), int(parts[1])
                    s = int(parts[2]) if len(parts) >= 3 else 0
                    return h + (m / 60.0) + (s / 3600.0)
            except ValueError:
                pass
        try:
            return float(expected_val)
        except ValueError:
            pass
    return 8.0


#intended to calculate an employee's work duration and attendance status.
def calculate_work_duration(history, record=None, date_str=None, return_parsed_times=False, group_rules=None, is_holiday=None):
    if group_rules is None:
        if record and isinstance(record, dict) and "group_rules" in record:
            group_rules = record["group_rules"]
        else:
            group_rules = {"group_name": "Default", "shift_in": "09:00", "lunch_in": "13:00", "lunch_out": "13:45", "shift_out": "18:00", "expected_hours": 8}
    if not record: 
        if return_parsed_times:
            return 0, "Absent", "", {'IN': '-', 'OUT': '-', 'LUNCH_IN': '-', 'LUNCH_OUT': '-'}, 0, 0
        return 0, "Absent", "", 0, 0
    
    # 1. Prepare and Smart-Filter History (Deduplicate garbage punches)
    raw_events = sorted(history if history else [], key=lambda x: x['time'])
    events = []
    for ev in raw_events:
        if not events:
            events.append(ev)
            continue
        
        time_diff = to_sec(ev['time']) - to_sec(events[-1]['time'])
        # Ignore same-mode punches within 5 minutes (garbage/duplicate scans)
        if ev['mode'] == events[-1]['mode'] and time_diff < 300:
            continue
        events.append(ev)
    
    # 1b. Smart reclassification: OUT followed by LUNCH_IN within 45 min
    #     means the OUT was actually a lunch scan (wrong mode at scanner)
    for i in range(len(events) - 1):
        if events[i]['mode'] == 'OUT' and events[i+1]['mode'] == 'LUNCH_IN':
            gap = to_sec(events[i+1]['time']) - to_sec(events[i]['time'])
            if 0 <= gap <= 2700:  # within 45 minutes
                events[i] = {**events[i], 'mode': 'LUNCH_IN'}
    
    # EXACT INTERVAL SUMMATION (Robust Hybrid Logic)
    total_sec = 0
    current_start = None
    last_stop = None
    has_lunch_scan = False
    
    first_in = None
    last_out = None
    first_lunch_in = None
    last_lunch_out = None
    
    for ev in events:
        m = ev['mode']
        t = to_sec(ev['time'])
        
        if m == 'IN' and first_in is None: first_in = t
        if m == 'OUT': last_out = t
        if m == 'LUNCH_IN' and first_lunch_in is None: first_lunch_in = t
        if m == 'LUNCH_OUT': last_lunch_out = t
        if m in ['LUNCH_IN', 'LUNCH_OUT']:
            has_lunch_scan = True
            
        if m in ['IN', 'LUNCH_OUT']:
            # If they scan IN multiple times without OUT, we just reset the start time to the latest IN
            # OR we ignore it. Usually, a new IN overrides if they were already working? 
            # It's safer to ignore duplicate INs (start is already set).
            if current_start is None:
                current_start = t
        elif m in ['OUT', 'LUNCH_IN']:
            if current_start is not None:
                total_sec += max(0, t - current_start)
                current_start = None
                last_stop = t
            else:
                # Missing IN punch (e.g. they started lunch, forgot to end it, and went OUT).
                lunch_dur_sec = max(0, to_sec(group_rules.get("lunch_out", "13:45")) - to_sec(group_rules.get("lunch_in", "13:00")))
                if lunch_dur_sec == 0: lunch_dur_sec = 2700
                if last_stop is not None and t > last_stop + lunch_dur_sec:
                    assumed_start = last_stop + lunch_dur_sec
                    total_sec += max(0, t - assumed_start)
                    last_stop = t
                    
    # Live time calculation (if still working and it's today)
    today_str = datetime.now().strftime('%Y-%m-%d')
    if not date_str: date_str = today_str
    is_past_day = date_str < today_str
    
    if current_start is not None and not is_past_day and int(datetime.now().strftime('%H')) < 20:
        curr_t = to_sec(datetime.now().strftime('%H:%M:%S'))
        if curr_t > current_start:
            total_sec += max(0, curr_t - current_start)

    # Standard lunch deduction if they forgot lunch scan but worked > 6h
    lunch_dur_sec = max(0, to_sec(group_rules.get("lunch_out", "13:45")) - to_sec(group_rules.get("lunch_in", "13:00")))
    if lunch_dur_sec == 0: lunch_dur_sec = 2700
    if not has_lunch_scan and total_sec >= 6 * 3600:
        total_sec = max(0, total_sec - lunch_dur_sec)


    
    # 5. Status Determination
    if is_holiday is None:
        is_holiday = bool(holidays_col.find_one({"date": date_str})) if holidays_col is not None else False
    if is_holiday: return total_sec, "Holiday", "", 0, 0

    in_t = to_sec(record.get('IN'))
    if not in_t and raw_events:
        in_t = to_sec(raw_events[0]['time'])

    out_t = to_sec(record.get('OUT'))
    
    # If missing punch (IN without OUT on a past day/late night), do not count work time
    if in_t and not out_t and (is_past_day or int(datetime.now().strftime('%H')) >= 20):
        total_sec = 0

    status = "Absent"
    if in_t:
        if out_t:
            shift_in_sec = to_sec(group_rules.get("shift_in", "09:00"))
            shift_out_sec = to_sec(group_rules.get("shift_out", "18:00"))
            
            # Calculate Lunch Duration
            l_in = to_sec(group_rules.get("lunch_in", "13:00"))
            l_out = to_sec(group_rules.get("lunch_out", "13:45"))
            lunch_duration_sec = max(0, l_out - l_in)
            if lunch_duration_sec == 0: lunch_duration_sec = 2700
                
            # Calculate the true shift total exactly as displayed on the UI
            shift_span = max(0, shift_out_sec - shift_in_sec)
            ui_shift_total = max(0, shift_span - lunch_duration_sec)
            
            # Expected seconds is directly from MongoDB expected_hours if present
            expected_hours = parse_expected_hours(group_rules.get("expected_hours", 8))
            expected_sec = expected_hours * 3600
            if total_sec >= expected_sec + 1800: # 30 min extra required
                status = "Overtime"
            elif total_sec < 4.5 * 3600:
                status = "Short Leave"
            elif total_sec <= 5.5 * 3600:
                status = "Half Day"
            elif total_sec < ui_shift_total: # strictly must complete the UI shift total hours → Early Exit
                status = "Early Exit"
            elif in_t > shift_in_sec + 300: # 5 min grace for late arrival
                status = "Late Arrival"
            else: 
                status = "Present"
        else:
            if is_past_day or int(datetime.now().strftime('%H')) >= 20:
                status = "Missing Punch"
            else:
                shift_in_sec = to_sec(group_rules.get("shift_in", "09:00"))
                if in_t > shift_in_sec + 300: # 5 min grace for late arrival
                    status = "Late Arrival"
                elif any(ev['mode'] == 'LUNCH_IN' for ev in events) and not any(ev['mode'] == 'LUNCH_OUT' for ev in events):
                    status = "On Lunch"
                else:
                    status = "Present"
    else:
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        is_sunday = dt.weekday() == 6
        if is_holiday: status = "Holiday"
        elif is_sunday: status = "Sunday"

    miss = []
    if in_t and not out_t and (is_past_day or int(datetime.now().strftime('%H')) >= 20): miss.append("Missing OUT")
    
    manual_reason = record.get('reason', '').strip()
    if manual_reason:
        miss.append(manual_reason)

    # Check for extra lunch time
    if first_lunch_in is not None and last_lunch_out is not None:
        actual_lunch = last_lunch_out - first_lunch_in
        if actual_lunch < 0: actual_lunch += 86400
        
        g_li = to_sec(group_rules.get("lunch_in", "13:00"))
        g_lo = to_sec(group_rules.get("lunch_out", "13:45"))
        allowed_lunch = max(0, g_lo - g_li)
        if allowed_lunch == 0: allowed_lunch = 2700
        
        # 5 minutes grace period
        if actual_lunch > allowed_lunch + 300:
            extra_mins = (actual_lunch - allowed_lunch) // 60
            miss.append(f"Extra Lunch: {extra_mins}m")
    
    # 6. Calculate shift total and time-short for Early Exit
    shift_in_sec_val  = to_sec(group_rules.get("shift_in",  "09:00"))
    shift_out_sec_val = to_sec(group_rules.get("shift_out", "18:00"))
    l_in_val  = to_sec(group_rules.get("lunch_in",  "13:00"))
    l_out_val = to_sec(group_rules.get("lunch_out", "13:45"))
    lunch_dur_val = max(0, l_out_val - l_in_val)
    if lunch_dur_val == 0: lunch_dur_val = 2700
    shift_span = max(0, shift_out_sec_val - shift_in_sec_val)
    shift_total_sec = max(0, shift_span - lunch_dur_val)   # expected net work seconds

    expected_hours_val = parse_expected_hours(group_rules.get("expected_hours", 8))
    expected_sec_val   = int(expected_hours_val * 3600)

    time_short_sec = max(0, shift_total_sec - max(0, total_sec)) if status == "Early Exit" else 0

    if return_parsed_times:
        parsed = {
            'IN': format_sec(first_in) if first_in is not None else '-',
            'OUT': format_sec(last_out) if last_out is not None else '-',
            'LUNCH_IN': format_sec(first_lunch_in) if first_lunch_in is not None else '-',
            'LUNCH_OUT': format_sec(last_lunch_out) if last_lunch_out is not None else '-'
        }
        return max(0, total_sec), status, ", ".join(miss), parsed, shift_total_sec, time_short_sec
    
    return max(0, total_sec), status, ", ".join(miss), shift_total_sec, time_short_sec

def get_enhanced_record(name, date_str, record, group_rules=None, is_holiday=None):
    """Calculate live stats and apply defaults for a specific employee record on a given date."""
    rec = {**record}
    if group_rules is None:
        if rec and "group_rules" in rec:
            group_rules = rec["group_rules"]

    history = rec.get('history', [])
    
    # Fallback: If Check-In (IN) is missing but there are punches, use the first punch time as IN
    if not rec.get('IN') and history:
        sorted_history = sorted(history, key=lambda x: x['time'])
        if sorted_history:
            rec['IN'] = sorted_history[0]['time']

    # Apply default OUT for past days or late night (DELETED)
    pass
    
    # Calculate live duration and status and get actual reconstructed scan times
    w, s, m, parsed_times, shift_total_sec, time_short_sec = calculate_work_duration(history, rec, date_str, return_parsed_times=True, group_rules=group_rules, is_holiday=is_holiday)
    t_str = format_sec(w)
    
    rec.update({
        "IN": parsed_times['IN'],
        "OUT": parsed_times['OUT'],
        "LUNCH_IN": parsed_times['LUNCH_IN'],
        "LUNCH_OUT": parsed_times['LUNCH_OUT'],
        "total_work": t_str,
        "total_work_live": t_str,
        "status_type": s,
        "missing_info": m,
        "shift_in": group_rules.get("shift_in", "09:00") if group_rules else "09:00",
        "group_rules": group_rules,
        "shift_total": format_sec(shift_total_sec),
        "time_short": format_sec(time_short_sec) if time_short_sec > 0 else ""
    })

    # ── Respect manually set special statuses ─────────────────────────────────
    # Remote Work / Out of Office / On Leave employees have no biometric punches.
    # If the original record carries a manual_status and the computed IN is '-'
    # (no biometric scan), restore the manual status so it isn't wiped to Absent.
    MANUAL_STATUSES = ('Remote Work', 'Out of Office', 'On Leave')
    manual = record.get('manual_status')
    if manual in MANUAL_STATUSES:
        rec['status_type'] = manual
        rec['manual_status'] = manual   # carry it forward

    return rec

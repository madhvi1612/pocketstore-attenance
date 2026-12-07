from flask import Blueprint, jsonify, render_template_string, request
from core.database import audit_logs_col

audit_bp = Blueprint("audit_ui", __name__)

AUDIT_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Audit Logs &amp; Movement Tracker</title>
<style>
  :root {
    --bg: #f1f5f9;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #4f46e5;
    --primary-soft: #eef2ff;
    --success: #15803d;
    --success-bg: #dcfce7;
    --danger: #b91c1c;
    --danger-bg: #fee2e2;
    --warn: #b45309;
    --warn-bg: #fef3c7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { background: var(--bg); color: var(--text); min-height: 100vh; }
  .topbar {
    background: #0f172a; color: #fff; padding: 14px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.15);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-badge {
    width: 36px; height: 36px; border-radius: 10px; background: var(--primary);
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 16px;
  }
  .brand h1 { font-size: 17px; font-weight: 800; letter-spacing: -0.2px; }
  .brand p { font-size: 12px; color: #94a3b8; }
  .top-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    font-size: 12px; font-weight: 700; padding: 6px 12px; border-radius: 999px;
    background: rgba(255,255,255,0.12); color: #e2e8f0;
  }
  .btn {
    border: none; border-radius: 10px; padding: 8px 14px; font-size: 13px; font-weight: 700;
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: 0.15s;
  }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-primary:hover { background: #4338ca; }
  .btn-ghost { background: rgba(255,255,255,0.12); color: #fff; }
  .btn-ghost:hover { background: rgba(255,255,255,0.2); }
  .btn-light { background: #fff; color: var(--text); border: 1px solid var(--border); }
  .btn-light:hover { background: #f8fafc; }
  .btn-danger { background: #ef4444; color: #fff; }
  .container { max-width: 1440px; margin: 0 auto; padding: 20px; }
  .auth-box {
    max-width: 420px; margin: 60px auto; background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 28px; box-shadow: 0 10px 30px rgba(15,23,42,0.08);
  }
  .auth-box h2 { font-size: 20px; font-weight: 800; margin-bottom: 6px; }
  .auth-box p { font-size: 13px; color: var(--muted); margin-bottom: 18px; }
  .field { margin-bottom: 12px; }
  .field label { display: block; font-size: 12px; font-weight: 700; color: var(--muted); margin-bottom: 4px; }
  .input, select {
    width: 100%; padding: 9px 12px; border: 1px solid var(--border); border-radius: 10px;
    font-size: 13px; background: #fff; color: var(--text); outline: none;
  }
  .input:focus, select:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(79,70,229,0.12); }
  .stats-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 18px;
  }
  .stat-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
  }
  .stat-label { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .stat-val { font-size: 26px; font-weight: 800; margin-top: 4px; }
  .filters-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 18px;
  }
  .filters-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 10px; align-items: end;
  }
  .table-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
  }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th {
    background: #f8fafc; text-align: left; padding: 11px 12px; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  td { padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
  tr:hover td { background: #f8fafc; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 800; white-space: nowrap;
  }
  .st-SUCCESS { background: var(--success-bg); color: var(--success); }
  .st-REJECTED { background: var(--danger-bg); color: var(--danger); }
  .st-FAILED { background: var(--danger-bg); color: var(--danger); }
  .st-WARNING { background: var(--warn-bg); color: var(--warn); }
  .cat-pill {
    display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700;
    background: var(--primary-soft); color: var(--primary);
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  .details-pre {
    margin-top: 6px; background: #0f172a; color: #e2e8f0; padding: 8px 10px; border-radius: 8px;
    font-size: 11px; overflow-x: auto; max-width: 460px; display: none;
  }
  .pager {
    display: flex; align-items: center; justify-content: space-between; padding: 12px 16px;
    background: #f8fafc; border-top: 1px solid var(--border); font-size: 13px; color: var(--muted);
  }
  .err-banner { background: var(--danger-bg); color: var(--danger); padding: 10px 12px; border-radius: 10px; font-size: 13px; font-weight: 700; margin-bottom: 12px; display: none; }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <div class="brand-badge">AL</div>
    <div>
      <h1>Audit Logs &amp; Movement Tracker</h1>
      <p>PostgreSQL Real-Time Activity Trail (Scans, Branches, Devices, Auth &amp; Admin)</p>
    </div>
  </div>
  <div class="top-actions">
    <a href="/devices" class="btn btn-ghost">Devices (IMEI)</a>
    <a href="/" class="btn btn-ghost">Scanner Home</a>
    <span id="sessionPill" class="pill" style="display:none;"></span>
    <button id="exportCsvBtn" class="btn btn-ghost" style="display:none;" onclick="exportCsv()">Export CSV</button>
    <button id="logoutBtn" class="btn btn-danger" style="display:none;" onclick="logoutAudit()">Log out</button>
  </div>
</div>

<div class="container">
  <div id="loginView" class="auth-box" style="display:none;">
    <h2>Admin / SuperAdmin Sign In</h2>
    <p>Sign in with your PocketStore or SuperAdmin credentials to view audit logs.</p>
    <div id="loginErr" class="err-banner"></div>
    <div class="field">
      <label>Username / Email</label>
      <input id="loginUser" class="input" type="text" placeholder="admin@company.com or superadmin">
    </div>
    <div class="field">
      <label>Password</label>
      <input id="loginPass" class="input" type="password" placeholder="Password" onkeydown="if(event.key==='Enter') doLogin()">
    </div>
    <button class="btn btn-primary" style="width:100%;justify-content:center;padding:11px;" onclick="doLogin()">Sign In</button>
  </div>

  <div id="mainView" style="display:none;">
    <div class="stats-grid">
      <div class="stat-card"><div class="stat-label">Total Movements</div><div id="stTotal" class="stat-val">0</div></div>
      <div class="stat-card"><div class="stat-label">Successful</div><div id="stSuccess" class="stat-val" style="color:var(--success);">0</div></div>
      <div class="stat-card"><div class="stat-label">Rejected / Blocked</div><div id="stRejected" class="stat-val" style="color:var(--danger);">0</div></div>
      <div class="stat-card"><div class="stat-label">Warnings</div><div id="stWarning" class="stat-val" style="color:var(--warn);">0</div></div>
    </div>

    <div class="filters-card">
      <div class="filters-grid">
        <div>
          <label class="stat-label">Search</label>
          <input id="fSearch" class="input" type="text" placeholder="Name, ID, IP, action, message..." onkeydown="if(event.key==='Enter') applyFilters()">
        </div>
        <div>
          <label class="stat-label">Category</label>
          <select id="fCategory" onchange="applyFilters()">
            <option value="">All Categories</option>
            <option value="ATTENDANCE">ATTENDANCE</option>
            <option value="SECURITY">SECURITY</option>
            <option value="EMPLOYEE">EMPLOYEE</option>
            <option value="DEVICE">DEVICE</option>
            <option value="AUTH">AUTH</option>
            <option value="ADMIN">ADMIN</option>
            <option value="SYNC">SYNC</option>
          </select>
        </div>
        <div>
          <label class="stat-label">Status</label>
          <select id="fStatus" onchange="applyFilters()">
            <option value="">All Statuses</option>
            <option value="SUCCESS">SUCCESS</option>
            <option value="REJECTED">REJECTED</option>
            <option value="FAILED">FAILED</option>
            <option value="WARNING">WARNING</option>
          </select>
        </div>
        <div>
          <label class="stat-label">Emp ID</label>
          <input id="fEmpId" class="input" type="text" placeholder="e.g. 51" onkeydown="if(event.key==='Enter') applyFilters()">
        </div>
        <div>
          <label class="stat-label">Branch</label>
          <input id="fBranch" class="input" type="text" placeholder="e.g. Branch 1" onkeydown="if(event.key==='Enter') applyFilters()">
        </div>
        <div>
          <label class="stat-label">From Date</label>
          <input id="fStart" class="input" type="date" onchange="applyFilters()">
        </div>
        <div>
          <label class="stat-label">To Date</label>
          <input id="fEnd" class="input" type="date" onchange="applyFilters()">
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="btn btn-primary" onclick="applyFilters()">Filter</button>
          <button class="btn btn-light" onclick="resetFilters()">Reset</button>
          <label style="font-size:12px;font-weight:700;display:flex;align-items:center;gap:4px;white-space:nowrap;">
            <input id="autoRefreshChk" type="checkbox" checked onchange="toggleAutoRefresh()"> Live
          </label>
        </div>
      </div>
    </div>

    <div id="apiErr" class="err-banner"></div>

    <div class="table-card">
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Category</th>
              <th>Action</th>
              <th>Status</th>
              <th>Employee</th>
              <th>Branch / Device</th>
              <th>Actor / IP</th>
              <th>Message &amp; Details</th>
            </tr>
          </thead>
          <tbody id="logsBody">
            <tr><td colspan="8" style="text-align:center;color:var(--muted);padding:32px;">Loading audit logs...</td></tr>
          </tbody>
        </table>
      </div>
      <div class="pager">
        <span id="pagerInfo">0 records</span>
        <div style="display:flex;gap:8px;">
          <button id="prevBtn" class="btn btn-light" onclick="prevPage()">Previous</button>
          <button id="nextBtn" class="btn btn-light" onclick="nextPage()">Next</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let currentOffset = 0;
const PAGE_LIMIT = 50;
let lastTotal = 0;
let lastRows = [];
let refreshTimer = null;

function getSession() {
  try {
    const urlKey = new URLSearchParams(window.location.search).get('api_key');
    if (urlKey) return { username: 'api_key', api_key: urlKey, school_college: '' };
    const s = localStorage.getItem('vibeid_kiosk_admin');
    if (s) {
      const parsed = JSON.parse(s);
      if (parsed && (parsed.api_key || parsed.username)) return parsed;
    }
  } catch (e) {}
  return null;
}

function showAuth() {
  document.getElementById('loginView').style.display = 'block';
  document.getElementById('mainView').style.display = 'none';
  document.getElementById('sessionPill').style.display = 'none';
  document.getElementById('logoutBtn').style.display = 'none';
  document.getElementById('exportCsvBtn').style.display = 'none';
  if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
}

function showMain(sess) {
  document.getElementById('loginView').style.display = 'none';
  document.getElementById('mainView').style.display = 'block';
  const pill = document.getElementById('sessionPill');
  pill.innerText = `${sess.name || sess.username}${sess.school_college ? ' • ' + sess.school_college : ''}`;
  pill.style.display = 'inline-block';
  document.getElementById('logoutBtn').style.display = 'inline-flex';
  document.getElementById('exportCsvBtn').style.display = 'inline-flex';
  fetchLogs();
  toggleAutoRefresh();
}

async function doLogin() {
  const u = document.getElementById('loginUser').value.trim();
  const p = document.getElementById('loginPass').value;
  const err = document.getElementById('loginErr');
  err.style.display = 'none';
  if (!u || !p) { err.innerText = 'Username and password are required'; err.style.display = 'block'; return; }
  try {
    const res = await fetch('/api/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ email: u, password: p })
    });
    const data = await res.json();
    if (!data.success || !data.user) {
      err.innerText = data.message || 'Login failed';
      err.style.display = 'block';
      return;
    }
    const sess = {
      username: data.user.username || u,
      name: data.user.name || u,
      role: data.user.role || 'admin',
      school_college: data.user.school_college || data.user.branch || '',
      branch: data.user.branch || data.user.school_college || '',
      api_key: data.user.api_key || ''
    };
    localStorage.setItem('vibeid_kiosk_admin', JSON.stringify(sess));
    showMain(sess);
  } catch (e) {
    err.innerText = 'Connection error: ' + e.message;
    err.style.display = 'block';
  }
}

function logoutAudit() {
  localStorage.removeItem('vibeid_kiosk_admin');
  showAuth();
}

function toggleAutoRefresh() {
  if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
  if (document.getElementById('autoRefreshChk').checked) {
    refreshTimer = setInterval(() => fetchLogs(true), 8000);
  }
}

function applyFilters() {
  currentOffset = 0;
  fetchLogs();
}

function resetFilters() {
  ['fSearch', 'fCategory', 'fStatus', 'fEmpId', 'fBranch', 'fStart', 'fEnd'].forEach(id => {
    document.getElementById(id).value = '';
  });
  applyFilters();
}

function prevPage() {
  if (currentOffset >= PAGE_LIMIT) { currentOffset -= PAGE_LIMIT; fetchLogs(); }
}

function nextPage() {
  if (currentOffset + PAGE_LIMIT < lastTotal) { currentOffset += PAGE_LIMIT; fetchLogs(); }
}

function esc(v) {
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function toggleDetails(id) {
  const el = document.getElementById('det-' + id);
  if (el) el.style.display = (el.style.display === 'block') ? 'none' : 'block';
}

async function fetchLogs(silent = false) {
  const sess = getSession();
  if (!sess) { showAuth(); return; }
  const errEl = document.getElementById('apiErr');
  errEl.style.display = 'none';

  const params = new URLSearchParams({
    limit: PAGE_LIMIT,
    offset: currentOffset,
    search: document.getElementById('fSearch').value.trim(),
    category: document.getElementById('fCategory').value,
    status: document.getElementById('fStatus').value,
    emp_id: document.getElementById('fEmpId').value.trim(),
    branch: document.getElementById('fBranch').value.trim(),
    start_date: document.getElementById('fStart').value,
    end_date: document.getElementById('fEnd').value
  });

  const headers = {};
  if (sess.api_key) headers['X-API-Key'] = sess.api_key;
  if (sess.username && sess.username !== 'api_key') headers['X-Admin-User'] = sess.username;

  try {
    const res = await fetch('/api/audit-logs?' + params.toString(), { headers });
    if (res.status === 401 || res.status === 403) {
      if (!silent) showAuth();
      return;
    }
    const data = await res.json();
    if (!data.success) {
      errEl.innerText = data.message || 'Failed to load audit logs';
      errEl.style.display = 'block';
      return;
    }
    const st = data.stats || {};
    document.getElementById('stTotal').innerText = st.total || 0;
    document.getElementById('stSuccess').innerText = st.success || 0;
    document.getElementById('stRejected').innerText = (st.rejected || 0) + (st.failed || 0);
    document.getElementById('stWarning').innerText = st.warning || 0;

    lastTotal = data.total || 0;
    lastRows = data.logs || [];
    renderRows(lastRows);
    const startIdx = lastTotal === 0 ? 0 : currentOffset + 1;
    const endIdx = Math.min(lastTotal, currentOffset + lastRows.length);
    document.getElementById('pagerInfo').innerText = `Showing ${startIdx}–${endIdx} of ${lastTotal} records`;
    document.getElementById('prevBtn').disabled = currentOffset === 0;
    document.getElementById('nextBtn').disabled = currentOffset + PAGE_LIMIT >= lastTotal;
  } catch (e) {
    if (!silent) {
      errEl.innerText = 'Error loading audit logs: ' + e.message;
      errEl.style.display = 'block';
    }
  }
}

function renderRows(rows) {
  const tbody = document.getElementById('logsBody');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:32px;">No matching audit log events found.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(r => {
    const hasDetails = r.details && Object.keys(r.details).length > 0;
    const empText = [r.emp_name, r.emp_id ? `ID: ${r.emp_id}` : ''].filter(Boolean).join(' • ') || '—';
    const locText = [r.branch, r.device_id].filter(Boolean).join(' • ') || '—';
    const actorText = [r.actor_username, r.ip_address].filter(Boolean).join(' • ') || '—';
    const stCls = 'st-' + esc((r.status || 'SUCCESS').toUpperCase());
    return `<tr>
      <td class="mono" style="white-space:nowrap;">${esc(r.created_at)}</td>
      <td><span class="cat-pill">${esc(r.category)}</span></td>
      <td class="mono"><b>${esc(r.action)}</b><div style="font-size:11px;color:var(--muted);">${esc(r.event_type)}</div></td>
      <td><span class="badge ${stCls}">${esc(r.status)}</span></td>
      <td>${esc(empText)}</td>
      <td>${esc(locText)}</td>
      <td class="mono">${esc(actorText)}</td>
      <td>
        <div>${esc(r.message)}</div>
        ${hasDetails ? `<button class="btn btn-light" style="padding:2px 8px;font-size:11px;margin-top:4px;" onclick="toggleDetails(${r.id})">Details</button>
        <pre id="det-${r.id}" class="details-pre">${esc(JSON.stringify(r.details, null, 2))}</pre>` : ''}
      </td>
    </tr>`;
  }).join('');
}

function exportCsv() {
  if (!lastRows.length) return;
  const cols = ['id', 'created_at', 'category', 'event_type', 'action', 'status', 'emp_id', 'emp_name', 'branch', 'device_id', 'actor_username', 'ip_address', 'endpoint', 'message'];
  const lines = [cols.join(',')].concat(lastRows.map(r =>
    cols.map(c => `"${String(r[c] == null ? '' : r[c]).replace(/"/g, '""')}"`).join(',')
  ));
  const blob = new Blob([lines.join('\n')], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `audit_logs_${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
}

(function init() {
  const sess = getSession();
  if (sess) showMain(sess);
  else showAuth();
})();
</script>
</body>
</html>
"""


@audit_bp.route("/audit-logs", methods=["GET"])
def audit_logs_screen():
    return render_template_string(AUDIT_HTML_TEMPLATE)


@audit_bp.route("/api/audit-logs", methods=["GET"])
def api_get_audit_logs():
    from api.routes import get_request_auth
    auth, err = get_request_auth()
    if err:
        return err

    filters = {
        "category": request.args.get("category", "").strip(),
        "status": request.args.get("status", "").strip(),
        "event_type": request.args.get("event_type", "").strip(),
        "emp_id": request.args.get("emp_id", "").strip(),
        "device_id": request.args.get("device_id", "").strip(),
        "start_date": request.args.get("start_date", "").strip(),
        "end_date": request.args.get("end_date", "").strip(),
        "search": request.args.get("search", "").strip(),
    }

    if auth.get("is_superadmin"):
        req_branch = request.args.get("branch", "").strip()
        if req_branch and req_branch.lower() not in ("all", "all organizations", "none"):
            filters["branch"] = req_branch
    else:
        filters["branch"] = (auth.get("school_college") or "").strip()

    try:
        limit = int(request.args.get("limit", 50))
    except Exception:
        limit = 50
    try:
        offset = int(request.args.get("offset", 0))
    except Exception:
        offset = 0

    result = audit_logs_col.query(filters=filters, limit=limit, offset=offset)
    return jsonify({
        "success": True,
        "logs": result["rows"],
        "total": result["total"],
        "stats": result["stats"],
    })

from flask import Blueprint, jsonify, render_template_string, request
from core.postgres_db import (
    resolve_device_identity,
    register_or_update_device,
    list_devices,
    set_device_status,
    delete_device,
)

devices_bp = Blueprint("devices_ui", __name__)

DEVICES_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Device &amp; IMEI Registry</title>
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
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: 0.15s; text-decoration: none;
  }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-primary:hover { background: #4338ca; }
  .btn-ghost { background: rgba(255,255,255,0.12); color: #fff; }
  .btn-ghost:hover { background: rgba(255,255,255,0.2); }
  .btn-light { background: #fff; color: var(--text); border: 1px solid var(--border); }
  .btn-light:hover { background: #f8fafc; }
  .btn-danger { background: #ef4444; color: #fff; }
  .btn-sm { padding: 5px 10px; font-size: 12px; border-radius: 8px; }
  .container { max-width: 1360px; margin: 0 auto; padding: 20px; }
  .auth-box {
    max-width: 420px; margin: 60px auto; background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 28px; box-shadow: 0 10px 30px rgba(15,23,42,0.08);
  }
  .auth-box h2 { font-size: 20px; font-weight: 800; margin-bottom: 6px; }
  .auth-box p { font-size: 13px; color: var(--muted); margin-bottom: 18px; }
  .field { margin-bottom: 10px; }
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
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 18px;
  }
  .card-title { font-size: 15px; font-weight: 800; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }
  .form-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; align-items: end;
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
  td { padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tr:hover td { background: #f8fafc; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 800; white-space: nowrap;
  }
  .st-active { background: var(--success-bg); color: var(--success); }
  .st-inactive { background: var(--danger-bg); color: var(--danger); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  .banner { padding: 10px 12px; border-radius: 10px; font-size: 13px; font-weight: 700; margin-bottom: 12px; display: none; }
  .err-banner { background: var(--danger-bg); color: var(--danger); }
  .ok-banner { background: var(--success-bg); color: var(--success); }
  .hint { font-size: 11px; color: var(--muted); margin-top: 4px; }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <div class="brand-badge">DV</div>
    <div>
      <h1>Device &amp; Unique IMEI Registry</h1>
      <p>Register scanner terminals with unique IMEI numbers per branch</p>
    </div>
  </div>
  <div class="top-actions">
    <span id="sessionPill" class="pill" style="display:none;"></span>
    <a href="/audit-logs" class="btn btn-ghost">Audit Logs</a>
    <a href="/" class="btn btn-ghost">Kiosk Home</a>
    <button id="logoutBtn" class="btn btn-danger" style="display:none;" onclick="logoutDevices()">Logout</button>
  </div>
</div>

<div class="container">
  <div id="loginView" class="auth-box" style="display:none;">
    <h2>Admin Sign In</h2>
    <p>Sign in with an Admin or SuperAdmin account to manage scanner devices and IMEI identities.</p>
    <div id="loginErr" class="banner err-banner"></div>
    <div class="field">
      <label>Username / Email</label>
      <input id="loginUser" class="input" type="text" placeholder="admin or superadmin">
    </div>
    <div class="field">
      <label>Password</label>
      <input id="loginPass" class="input" type="password" placeholder="Enter password" onkeydown="if(event.key==='Enter') doLogin()">
    </div>
    <button class="btn btn-primary" style="width:100%;justify-content:center;margin-top:6px;" onclick="doLogin()">Sign In</button>
  </div>

  <div id="mainView" style="display:none;">
    <div class="stats-grid">
      <div class="stat-card"><div class="stat-label">Total Devices</div><div id="stTotal" class="stat-val">0</div></div>
      <div class="stat-card"><div class="stat-label">Active Scanners</div><div id="stActive" class="stat-val" style="color:var(--success);">0</div></div>
      <div class="stat-card"><div class="stat-label">Inactive / Disabled</div><div id="stInactive" class="stat-val" style="color:var(--danger);">0</div></div>
      <div class="stat-card"><div class="stat-label">Branches Covered</div><div id="stBranches" class="stat-val" style="color:var(--primary);">0</div></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span id="formHeading">Register New Device with Unique IMEI</span>
        <button id="cancelEditBtn" class="btn btn-light btn-sm" style="display:none;" onclick="resetDeviceForm()">Cancel Edit</button>
      </div>
      <div id="formErr" class="banner err-banner"></div>
      <div id="formOk" class="banner ok-banner"></div>
      <div class="form-grid">
        <div class="field" style="margin:0;">
          <label>Device ID *</label>
          <input id="fDeviceId" class="input mono" type="text" placeholder="e.g. DEVICE-01">
        </div>
        <div class="field" style="margin:0;">
          <label>Unique IMEI Number (14-16 digits) *</label>
          <input id="fImei" class="input mono" type="text" maxlength="20" placeholder="e.g. 356938035643809" oninput="updateImeiHint()">
          <div id="imeiHint" class="hint">0 / 15 digits</div>
        </div>
        <div class="field" style="margin:0;">
          <label>Device Name / Location</label>
          <input id="fDeviceName" class="input" type="text" placeholder="e.g. Main Gate Tablet">
        </div>
        <div class="field" style="margin:0;">
          <label>Assigned Branch *</label>
          <input id="fBranch" class="input" type="text" placeholder="e.g. Branch 1">
        </div>
        <div style="display:flex;gap:8px;">
          <button id="saveBtn" class="btn btn-primary" onclick="saveDevice()">Add Device</button>
        </div>
      </div>
    </div>

    <div class="card" style="padding:14px 18px;">
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:space-between;">
        <div style="display:flex;gap:10px;flex:1;min-width:240px;">
          <input id="qSearch" class="input" type="text" placeholder="Search by Device ID, IMEI, name, or branch..." onkeydown="if(event.key==='Enter') loadDevices()">
          <button class="btn btn-primary" onclick="loadDevices()">Search</button>
          <button class="btn btn-light" onclick="document.getElementById('qSearch').value=''; loadDevices()">Reset</button>
        </div>
        <button class="btn btn-light" onclick="loadDevices()">Refresh</button>
      </div>
    </div>

    <div class="table-card">
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Device ID</th>
              <th>Unique IMEI</th>
              <th>Device Name</th>
              <th>Assigned Branch</th>
              <th>Status</th>
              <th>Updated By / At</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="devicesBody">
            <tr><td colspan="7" style="text-align:center;color:var(--muted);padding:32px;">Loading devices...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let editingDeviceId = null;

function getSession() {
  try {
    const s = localStorage.getItem('vibeid_kiosk_admin');
    if (s) {
      const p = JSON.parse(s);
      if (p && (p.api_key || p.username)) return p;
    }
  } catch (e) {}
  return null;
}

function authHeaders(jsonBody = false) {
  const sess = getSession() || {};
  const h = {};
  if (jsonBody) h['Content-Type'] = 'application/json';
  if (sess.api_key) h['X-API-Key'] = sess.api_key;
  if (sess.username && sess.username !== 'api_key') h['X-Admin-User'] = sess.username;
  return h;
}

function showAuth() {
  document.getElementById('loginView').style.display = 'block';
  document.getElementById('mainView').style.display = 'none';
  document.getElementById('sessionPill').style.display = 'none';
  document.getElementById('logoutBtn').style.display = 'none';
}

function showMain(sess) {
  document.getElementById('loginView').style.display = 'none';
  document.getElementById('mainView').style.display = 'block';
  const pill = document.getElementById('sessionPill');
  pill.innerText = `${sess.name || sess.username}${sess.school_college ? ' • ' + sess.school_college : ''}`;
  pill.style.display = 'inline-block';
  document.getElementById('logoutBtn').style.display = 'inline-flex';

  const branchInput = document.getElementById('fBranch');
  const isSuper = String(sess.role || '').toLowerCase() === 'superadmin';
  if (!isSuper && (sess.branch || sess.school_college)) {
    branchInput.value = sess.branch || sess.school_college;
    branchInput.readOnly = true;
  } else {
    branchInput.readOnly = false;
  }
  loadDevices();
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

function logoutDevices() {
  localStorage.removeItem('vibeid_kiosk_admin');
  showAuth();
}

function esc(v) {
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function updateImeiHint() {
  const raw = document.getElementById('fImei').value.replace(/[\s\-]+/g, '');
  const el = document.getElementById('imeiHint');
  const len = raw.length;
  const digitsOnly = /^\d*$/.test(raw);
  el.innerText = `${len} / 15 digits` + (!digitsOnly && len > 0 ? ' (numbers only)' : '');
  el.style.color = (len >= 14 && len <= 16 && digitsOnly) ? 'var(--success)' : 'var(--muted)';
}

function showMsg(errText, okText) {
  const errEl = document.getElementById('formErr');
  const okEl = document.getElementById('formOk');
  errEl.style.display = errText ? 'block' : 'none';
  errEl.innerText = errText || '';
  okEl.style.display = okText ? 'block' : 'none';
  okEl.innerText = okText || '';
}

function resetDeviceForm() {
  editingDeviceId = null;
  document.getElementById('formHeading').innerText = 'Register New Device with Unique IMEI';
  document.getElementById('saveBtn').innerText = 'Add Device';
  document.getElementById('cancelEditBtn').style.display = 'none';
  document.getElementById('fDeviceId').disabled = false;
  document.getElementById('fDeviceId').value = '';
  document.getElementById('fImei').value = '';
  document.getElementById('fDeviceName').value = '';
  const sess = getSession();
  if (sess && String(sess.role || '').toLowerCase() === 'superadmin') {
    document.getElementById('fBranch').value = '';
  }
  updateImeiHint();
}

function startEdit(dev) {
  editingDeviceId = dev.device_id;
  showMsg('', '');
  document.getElementById('formHeading').innerText = `Edit Device: ${dev.device_id}`;
  document.getElementById('saveBtn').innerText = 'Update Device';
  document.getElementById('cancelEditBtn').style.display = 'inline-flex';
  document.getElementById('fDeviceId').value = dev.device_id || '';
  document.getElementById('fDeviceId').disabled = true;
  document.getElementById('fImei').value = dev.imei || '';
  document.getElementById('fDeviceName').value = dev.device_name || '';
  document.getElementById('fBranch').value = dev.branch || '';
  updateImeiHint();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function saveDevice() {
  showMsg('', '');
  const device_id = document.getElementById('fDeviceId').value.trim();
  const imei = document.getElementById('fImei').value.trim();
  const device_name = document.getElementById('fDeviceName').value.trim();
  const branch = document.getElementById('fBranch').value.trim();

  if (!device_id || !imei || !branch) {
    showMsg('Device ID, Unique IMEI Number, and Assigned Branch are all required.', '');
    return;
  }

  try {
    const url = editingDeviceId ? `/api/devices/${encodeURIComponent(editingDeviceId)}` : '/api/devices';
    const method = editingDeviceId ? 'PUT' : 'POST';
    const res = await fetch(url, {
      method,
      headers: authHeaders(true),
      body: JSON.stringify({ device_id, imei, device_name, branch })
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      showMsg(data.message || 'Failed to save device.', '');
      return;
    }
    const wasEdit = Boolean(editingDeviceId);
    resetDeviceForm();
    showMsg('', wasEdit ? `Device ${device_id} updated.` : `Device ${device_id} registered with unique IMEI.`);
    loadDevices();
  } catch (e) {
    showMsg('Network error: ' + e.message, '');
  }
}

async function toggleStatus(deviceId, newStatus) {
  showMsg('', '');
  try {
    const res = await fetch(`/api/devices/${encodeURIComponent(deviceId)}/status`, {
      method: 'POST',
      headers: authHeaders(true),
      body: JSON.stringify({ is_active: newStatus })
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      showMsg(data.message || 'Status update failed.', '');
      return;
    }
    showMsg('', `Device ${deviceId} marked ${newStatus ? 'Active' : 'Inactive'}.`);
    loadDevices();
  } catch (e) {
    showMsg('Network error: ' + e.message, '');
  }
}

async function removeDevice(deviceId) {
  if (!confirm(`Delete device '${deviceId}'? Scanners using this device/IMEI will be blocked until re-registered.`)) return;
  showMsg('', '');
  try {
    const res = await fetch(`/api/devices/${encodeURIComponent(deviceId)}`, {
      method: 'DELETE',
      headers: authHeaders(false)
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      showMsg(data.message || 'Delete failed.', '');
      return;
    }
    showMsg('', `Device ${deviceId} deleted.`);
    loadDevices();
  } catch (e) {
    showMsg('Network error: ' + e.message, '');
  }
}

async function loadDevices() {
  const sess = getSession();
  if (!sess) { showAuth(); return; }
  const q = document.getElementById('qSearch').value.trim();
  const params = new URLSearchParams();
  if (q) params.set('search', q);
  try {
    const res = await fetch('/api/devices?' + params.toString(), { headers: authHeaders(false) });
    if (res.status === 401 || res.status === 403) { showAuth(); return; }
    const data = await res.json();
    if (!data.success) {
      showMsg(data.message || 'Failed to load devices.', '');
      return;
    }
    const st = data.stats || {};
    document.getElementById('stTotal').innerText = st.total || 0;
    document.getElementById('stActive').innerText = st.active || 0;
    document.getElementById('stInactive').innerText = st.inactive || 0;
    document.getElementById('stBranches').innerText = st.branches || 0;

    const tbody = document.getElementById('devicesBody');
    const rows = data.devices || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--muted);padding:32px;">No registered devices found.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(d => {
      const isAct = Number(d.is_active) === 1;
      const devJson = JSON.stringify(d).replace(/'/g, '&#39;');
      return `<tr>
        <td class="mono"><b>${esc(d.device_id)}</b></td>
        <td class="mono">${d.imei ? esc(d.imei) : '<span style="color:var(--warn);font-weight:700;">Not Set</span>'}</td>
        <td>${esc(d.device_name || '—')}</td>
        <td><b>${esc(d.branch)}</b></td>
        <td><span class="badge ${isAct ? 'st-active' : 'st-inactive'}">${isAct ? 'ACTIVE' : 'INACTIVE'}</span></td>
        <td style="font-size:12px;color:var(--muted);">${esc(d.updated_by || '—')}<br>${esc(d.updated_at || '')}</td>
        <td>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-light btn-sm" onclick='startEdit(${devJson})'>Edit</button>
            <button class="btn btn-light btn-sm" onclick="toggleStatus('${esc(d.device_id)}', ${isAct ? 0 : 1})">${isAct ? 'Disable' : 'Enable'}</button>
            <button class="btn btn-danger btn-sm" onclick="removeDevice('${esc(d.device_id)}')">Delete</button>
          </div>
        </td>
      </tr>`;
    }).join('');
  } catch (e) {
    showMsg('Network error loading devices: ' + e.message, '');
  }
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


def _resolve_target_branch(auth, requested_branch):
    if auth.get("is_superadmin"):
        return str(requested_branch or "").strip()
    return str(auth.get("school_college") or "").strip()


def _can_manage_device(auth, device_row):
    if auth.get("is_superadmin"):
        return True
    admin_branch = str(auth.get("school_college") or "").strip().lower()
    dev_branch = str(device_row.get("branch") or "").strip().lower()
    return bool(admin_branch and dev_branch and admin_branch == dev_branch)


@devices_bp.route("/devices", methods=["GET"])
def devices_screen():
    return render_template_string(DEVICES_HTML_TEMPLATE)


@devices_bp.route("/api/devices", methods=["GET"])
def api_list_devices():
    from api.routes import get_request_auth
    auth, err = get_request_auth()
    if err:
        return err

    if auth.get("is_superadmin"):
        branch = request.args.get("branch", "").strip() or None
        if branch and branch.lower() in ("all", "all organizations", "none"):
            branch = None
    else:
        branch = (auth.get("school_college") or "").strip()

    search = request.args.get("search", "").strip() or None
    include_inactive = request.args.get("include_inactive", "1").strip() != "0"
    res = list_devices(branch=branch, search=search, include_inactive=include_inactive)
    return jsonify({
        "success": True,
        "devices": res["devices"],
        "stats": res["stats"],
    })


@devices_bp.route("/api/devices", methods=["POST"])
def api_create_device():
    from api.routes import get_request_auth, _normalize_branch, _audit
    auth, err = get_request_auth()
    if err:
        return err

    data = request.get_json(silent=True) or {}
    device_id = str(data.get("device_id") or "").strip()
    imei = data.get("imei")
    device_name = str(data.get("device_name") or "").strip()
    target_branch = _resolve_target_branch(auth, data.get("branch"))

    if not device_id:
        return jsonify({"success": False, "message": "device_id is required."}), 400
    if not _normalize_branch(target_branch):
        return jsonify({"success": False, "message": "A valid branch is required to add a device."}), 400

    try:
        saved = register_or_update_device(
            device_id=device_id,
            branch=target_branch,
            imei=imei,
            device_name=device_name,
            updated_by=auth.get("username", ""),
            is_active=1,
            require_imei=True,
            create_only=True,
        )
        _audit(
            "DEVICE_CREATED",
            f"Registered device {saved['device_id']} (IMEI {saved['imei']}) for {saved['branch']}",
            status="SUCCESS",
            category="DEVICE",
            auth=auth,
            branch=saved["branch"],
            device_id=saved["device_id"],
            message=f"Added device {saved['device_id']} with unique IMEI {saved['imei']}",
            details={"imei": saved["imei"], "device_name": saved["device_name"]},
        )
        return jsonify({"success": True, "device": saved}), 201
    except ValueError as ve:
        msg = str(ve)
        status_code = 409 if "already registered" in msg.lower() else 400
        return jsonify({"success": False, "message": msg}), status_code
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@devices_bp.route("/api/devices/<path:device_id>", methods=["PUT", "PATCH"])
def api_update_device(device_id):
    from api.routes import get_request_auth, _normalize_branch, _audit
    auth, err = get_request_auth()
    if err:
        return err

    existing = resolve_device_identity(device_id=device_id, include_inactive=True)
    if not existing:
        return jsonify({"success": False, "message": f"Device '{device_id}' not found."}), 404
    if not _can_manage_device(auth, existing):
        return jsonify({"success": False, "message": "Forbidden: device belongs to another branch."}), 403

    data = request.get_json(silent=True) or {}
    target_branch = _resolve_target_branch(auth, data.get("branch") if "branch" in data else existing["branch"])
    if not _normalize_branch(target_branch):
        return jsonify({"success": False, "message": "A valid branch is required."}), 400

    imei_val = data.get("imei") if "imei" in data else existing.get("imei")
    name_val = data.get("device_name") if "device_name" in data else existing.get("device_name")
    active_val = data.get("is_active") if "is_active" in data else existing.get("is_active", 1)

    try:
        saved = register_or_update_device(
            device_id=existing["device_id"],
            branch=target_branch,
            imei=imei_val,
            device_name=name_val,
            updated_by=auth.get("username", ""),
            is_active=active_val,
            require_imei=bool("imei" in data and not str(data.get("imei") or "").strip()),
            create_only=False,
        )
        _audit(
            "DEVICE_UPDATED",
            f"Updated device {saved['device_id']}",
            status="SUCCESS",
            category="DEVICE",
            auth=auth,
            branch=saved["branch"],
            device_id=saved["device_id"],
            message=f"Updated device {saved['device_id']} (IMEI {saved['imei'] or 'unset'})",
            details={"imei": saved["imei"], "device_name": saved["device_name"], "is_active": saved["is_active"]},
        )
        return jsonify({"success": True, "device": saved})
    except ValueError as ve:
        msg = str(ve)
        status_code = 409 if "already registered" in msg.lower() else 400
        return jsonify({"success": False, "message": msg}), status_code
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@devices_bp.route("/api/devices/<path:device_id>/status", methods=["POST"])
def api_toggle_device_status(device_id):
    from api.routes import get_request_auth, _audit
    auth, err = get_request_auth()
    if err:
        return err

    existing = resolve_device_identity(device_id=device_id, include_inactive=True)
    if not existing:
        return jsonify({"success": False, "message": f"Device '{device_id}' not found."}), 404
    if not _can_manage_device(auth, existing):
        return jsonify({"success": False, "message": "Forbidden: device belongs to another branch."}), 403

    data = request.get_json(silent=True) or {}
    is_active = 1 if int(data.get("is_active", 1)) else 0
    try:
        updated = set_device_status(existing["device_id"], is_active, updated_by=auth.get("username", ""))
        _audit(
            "DEVICE_STATUS_CHANGED",
            f"Marked device {existing['device_id']} {'Active' if is_active else 'Inactive'}",
            status="SUCCESS",
            category="DEVICE",
            auth=auth,
            branch=existing["branch"],
            device_id=existing["device_id"],
            message=f"Device {existing['device_id']} is now {'Active' if is_active else 'Inactive'}",
            details={"imei": existing.get("imei", ""), "is_active": is_active},
        )
        return jsonify({"success": True, "device": updated})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@devices_bp.route("/api/devices/<path:device_id>", methods=["DELETE"])
def api_delete_device(device_id):
    from api.routes import get_request_auth, _audit
    auth, err = get_request_auth()
    if err:
        return err

    existing = resolve_device_identity(device_id=device_id, include_inactive=True)
    if not existing:
        return jsonify({"success": False, "message": f"Device '{device_id}' not found."}), 404
    if not _can_manage_device(auth, existing):
        return jsonify({"success": False, "message": "Forbidden: device belongs to another branch."}), 403

    try:
        deleted = delete_device(existing["device_id"])
        _audit(
            "DEVICE_DELETED",
            f"Deleted device {existing['device_id']}",
            status="SUCCESS",
            category="DEVICE",
            auth=auth,
            branch=existing["branch"],
            device_id=existing["device_id"],
            message=f"Removed device {existing['device_id']} (IMEI {existing.get('imei') or 'unset'})",
            details={"imei": existing.get("imei", "")},
        )
        return jsonify({"success": True, "device": deleted})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

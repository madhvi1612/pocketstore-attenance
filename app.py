#starts a web server, loads an AI model, runs background attendance-related tasks, and periodically sends reports or processes failed synchronizations

import os

# Cap native BLAS/OpenMP/ONNX thread pools before any numeric or AI libraries are imported
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NO_ALBUMENTATIONS_UPDATE"):
    os.environ.setdefault(_env_key, "1")

from flask import Flask   #Flask — creates the web application and handles HTTP requests.
from flask_cors import CORS  #configures Cross-Origin Resource Sharing so browsers can make requests from permitted origins.
from api.routes import bp  # imports a Flask Blueprint containing API routes, such as login, attendance, or reports.
from api.audit_ui import audit_bp  # imports Audit Log screen and query API blueprint
from api.devices_ui import devices_bp  # imports Device & Unique IMEI Registry screen and API blueprint
import threading      # allows background tasks to run in separate threads
import time           # makes the program pause for a specific number of seconds

from core.ai_model import reload_brain  #loads the AI model at startup
from services.background_service import startup_catchup, check_and_send_missing_punches
from services.report_service import check_and_send_daily_report

app = Flask(__name__)           #creates a Flask application instance, which is the central object in a Flask app.
CORS(app)                       #allowing a frontend hosted on a different origin to communicate with your backend.

app.register_blueprint(bp)      #register the blueprint with the Flask application instance.
app.register_blueprint(audit_bp)
app.register_blueprint(devices_bp)


def _run_scheduler():
    startup_catchup()
    while True:
        time.sleep(600)  # Every 10 mins
        try:
            from services.pocketstore_sync import fetch_pocketstore_staff
            fetch_pocketstore_staff()
        except Exception as sync_err:
            print(f"[Scheduler] Staff sync skipped: {sync_err}")
        check_and_send_daily_report()
        check_and_send_missing_punches()


if __name__ == '__main__':      #code inside the block executes when you run this file directly
    reload_brain()              #reloads or initializes the AI model used by your application
    threading.Thread(target=_run_scheduler, daemon=True, name="bg-scheduler").start()
    app.run(host='0.0.0.0', port=5050, threaded=True)

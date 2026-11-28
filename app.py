#starts a web server, loads an AI model, runs background attendance-related tasks, and periodically sends reports or processes failed synchronizations

import os
from flask import Flask   #Flask — creates the web application and handles HTTP requests.
from flask_cors import CORS  #configures Cross-Origin Resource Sharing so browsers can make requests from permitted origins.
from api.routes import bp  # imports a Flask Blueprint containing API routes, such as login, attendance, or reports.
import threading      # allows background tasks to run in separate threads
import time           # makes the program pause for a specific number of seconds

from core.ai_model import reload_brain  #loads the AI model at startup
from services.background_service import auto_fix_missing_punches_at_night, startup_catchup, check_and_send_missing_punches
from services.report_service import check_and_send_daily_report, process_failed_syncs

app = Flask(__name__)           #creates a Flask application instance, which is the central object in a Flask app.
CORS(app)                       #allowing a frontend hosted on a different origin to communicate with your backend.

app.register_blueprint(bp)      #register the blueprint with the Flask application instance.

if __name__ == '__main__':      #code inside the block executes when you run this file directly
    reload_brain()              #reloads or initializes the AI model used by your application
    threading.Thread(target=startup_catchup, daemon=True).start()
    threading.Thread(target=auto_fix_missing_punches_at_night, daemon=True).start()

    def run_scheduler():
        while True:
            check_and_send_daily_report()
            check_and_send_missing_punches()
            process_failed_syncs()
            time.sleep(600) # Every 10 mins

    threading.Thread(target=run_scheduler, daemon=True).start()
    app.run(host='0.0.0.0', port=5050, threaded=True)

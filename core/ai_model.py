#This Python code is the initialization and face-recognition setup for an AI-based attendance 
# with anti-spoofing protection( live face from presentation attacks, such as a photograph or a face displayed on a screen.).

import os
import sqlite3
import pickle
import numpy as np
from insightface.app import FaceAnalysis    #Detects faces and extracts facial features using InsightFace.
import onnxruntime                          #Runs AI models saved in ONNX format.
from core.config import BASE_DIR, DB_PATH, MODELS_DIR    #imports configuration, including database paths and model directories.


#This configures which hardware ONNX Runtime can use to execute AI models
print("Initializing HIGH-SPEED AI Engines...")
providers = [('DmlExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']

#This creates an InsightFace analysis application using the buffalo_s model package.
face_app = FaceAnalysis(name='buffalo_s', providers=providers)
face_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.2)

#Loading the anti-spoofing models
#Anti-spoofing attempts to distinguish a genuine, live face from presentation attacks, such as a photograph or a face displayed on a screen.
try:
    spoof_v2 = onnxruntime.InferenceSession(os.path.join(MODELS_DIR, "MiniFASNetV2.onnx"), providers=providers)   #An InferenceSession loads an ONNX model and prepares it to run predictions.
    spoof_v1 = onnxruntime.InferenceSession(os.path.join(MODELS_DIR, "MiniFASNetV1SE.onnx"), providers=providers)
    spoof_input_name = spoof_v2.get_inputs()[0].name
except Exception as e:
    print(f"⚠️ Anti-Spoof Error: {e}")
    spoof_v2 = spoof_v1 = spoof_input_name = None


#This dictionary stores information the application can reuse without repeatedly querying the database.
state = {
    "known_names": [],
    "known_embeddings": None,
    "last_punch_timestamps": {}
}

from core.postgres_db import get_connection, release_connection
from core.database import registered_faces_col

#it job is to load registered face embeddings from PostgreSQL into memory.
def reload_brain():
    names, embs = [], []
    # 1. Primary: Load from SQLite registered_faces (fast, reliable, no postgres dependency)
    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT name, avg_embedding FROM registered_faces WHERE is_active = 1")
            for name, blob in cursor.fetchall():
                if blob and name:
                    names.append(name.strip())
                    embs.append(pickle.loads(blob))
            conn.close()
            if names:
                state["known_names"] = names
                state["known_embeddings"] = np.array(embs) if embs else None
                print(f"AI Brain Loaded from SQLite: {len(names)} faces ready.")
                return
        except Exception as e:
            print(f"[SQLite reload_brain] {e}")

    # 2. Secondary fallback: PostgreSQL if configured
    try:
        conn = get_connection(safe=True)
        if conn:
            with conn.cursor() as cur:
                cur.execute("SELECT name, avg_embedding FROM employees WHERE is_active = 1")
                for name, blob in cur.fetchall():
                    if blob and name:
                        names.append(name.strip())
                        embs.append(pickle.loads(blob))
            release_connection(conn)
            if names:
                state["known_names"] = names
                state["known_embeddings"] = np.array(embs) if embs else None
                print(f"AI Brain Updated from PostgreSQL: {len(names)} faces loaded.")
    except Exception:
        pass



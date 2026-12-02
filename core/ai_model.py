#This Python code is the initialization and face-recognition setup for an AI-based attendance 
# with anti-spoofing protection( live face from presentation attacks, such as a photograph or a face displayed on a screen.).

import os
import sqlite3
import pickle
import threading
import numpy as np
import cv2
from insightface.app import FaceAnalysis    #Detects faces and extracts facial features using InsightFace.
import onnxruntime                          #Runs AI models saved in ONNX format.
from core.config import BASE_DIR, DB_PATH, MODELS_DIR    #imports configuration, including database paths and model directories.

# Limit OpenCV internal worker threads (important on CloudLinux NPROC-limited hosts)
try:
    cv2.setNumThreads(1)
except Exception:
    pass

#This configures which hardware ONNX Runtime can use to execute AI models
print("Initializing HIGH-SPEED AI Engines...")
providers = [('DmlExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider'] if os.name == 'nt' else ['CPUExecutionProvider']

# Bound ONNX Runtime native thread pools to prevent per-session CPU-core thread explosion
_ort_opts = onnxruntime.SessionOptions()
_ort_opts.intra_op_num_threads = 1
_ort_opts.inter_op_num_threads = 1
_ort_opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

#This creates an InsightFace analysis application using the buffalo_s model package.
face_app = FaceAnalysis(name='buffalo_s', providers=providers)
face_app.prepare(ctx_id=0 if os.name == 'nt' else -1, det_size=(640, 640), det_thresh=0.2)

#Loading the anti-spoofing models
#Anti-spoofing attempts to distinguish a genuine, live face from presentation attacks, such as a photograph or a face displayed on a screen.
try:
    spoof_v2 = onnxruntime.InferenceSession(os.path.join(MODELS_DIR, "MiniFASNetV2.onnx"), sess_options=_ort_opts, providers=providers)   #An InferenceSession loads an ONNX model and prepares it to run predictions.
    spoof_v1 = onnxruntime.InferenceSession(os.path.join(MODELS_DIR, "MiniFASNetV1SE.onnx"), sess_options=_ort_opts, providers=providers)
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
_brain_lock = threading.Lock()
_brain_loaded = False

from core.mariadb_db import get_connection, release_connection
from core.database import registered_faces_col

#it job is to load registered face embeddings from PostgreSQL into memory.
def reload_brain():
    global _brain_loaded
    names, embs = [], []
    state["known_names"] = []
    state["known_embeddings"] = None
    # 1. Primary: Load from SQLite registered_faces (fast, reliable, no postgres dependency)
    if os.path.exists(DB_PATH):
        conn = None
        try:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            cursor = conn.cursor()
            cursor.execute("SELECT name, avg_embedding FROM registered_faces WHERE is_active = 1")
            for name, blob in cursor.fetchall():
                if blob and name:
                    names.append(name.strip())
                    embs.append(pickle.loads(blob))
            if names:
                state["known_names"] = names
                state["known_embeddings"] = np.array(embs) if embs else None
                _brain_loaded = True
                print(f"AI Brain Loaded from SQLite: {len(names)} faces ready.")
                return
        except Exception as e:
            print(f"[SQLite reload_brain] {e}")
        finally:
            if conn:
                conn.close()

    # 2. Secondary fallback: MariaDB/PostgreSQL if configured
    conn = None
    try:
        conn = get_connection(safe=True)
        if conn:
            with conn.cursor() as cur:
                cur.execute("SELECT name, avg_embedding FROM employees WHERE is_active = 1")
                rows = cur.fetchall()
                for row in rows:
                    name = row.get("name") if isinstance(row, dict) else None
                    blob = row.get("avg_embedding") if isinstance(row, dict) else None
                    if blob and name:
                        try:
                            embedding = pickle.loads(bytes(blob))
                            if getattr(embedding, "shape", None) == (512,) or getattr(embedding, "size", 0) == 512:
                                names.append(name.strip())
                                embs.append(embedding)
                            else:
                                print(f"[MariaDB reload_brain] Invalid embedding shape for {name}")
                        except Exception as emb_err:
                            print(f"[MariaDB reload_brain] Could not decode embedding for {name}: {emb_err}")
            if names:
                state["known_names"] = names
                state["known_embeddings"] = np.array(embs) if embs else None
                print(f"AI Brain Updated from DB: {len(names)} faces loaded.")
    except Exception as e:
        print(f"[MariaDB reload_brain] {e}")
    finally:
        release_connection(conn)
        _brain_loaded = True


def ensure_brain_loaded():
    """Lazy-load embeddings once when running under WSGI where __main__ is skipped."""
    if _brain_loaded:
        return
    with _brain_lock:
        if not _brain_loaded:
            reload_brain()



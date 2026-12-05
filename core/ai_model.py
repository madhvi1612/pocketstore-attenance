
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
    "known_emp_ids": [],
    "known_embeddings": None,
    "last_punch_timestamps": {}
}
_brain_lock = threading.Lock()
_brain_loaded = False

from core.mariadb_db import get_connection, release_connection
from core.database import registered_faces_col

#it job is to load registered face embeddings from MariaDB and SQLite into memory.
def reload_brain():
    global _brain_loaded
    names, emp_ids, embs = [], [], []
    seen_keys = set()

    def _add_face(name_val, blob_val, emp_id_val):
        if not blob_val or not name_val:
            return
        clean_name = str(name_val).strip()
        clean_emp_id = str(emp_id_val).strip() if emp_id_val is not None else ""
        dedup_key = f"id:{clean_emp_id}" if clean_emp_id else f"name:{clean_name.lower()}"
        if dedup_key in seen_keys:
            return
        try:
            vec = np.asarray(pickle.loads(blob_val), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            seen_keys.add(dedup_key)
            names.append(clean_name)
            emp_ids.append(clean_emp_id)
            embs.append(vec)
        except Exception:
            pass

    # 1. Primary: Load from MariaDB employees table (authoritative ACID store)
    conn = None
    try:
        conn = get_connection(safe=True)
        if conn:
            with conn.cursor() as cur:
                cur.execute("SELECT name, avg_embedding, emp_id FROM employees WHERE is_active = 1")
                for row in cur.fetchall():
                    if isinstance(row, dict):
                        _add_face(row.get("name"), row.get("avg_embedding"), row.get("emp_id"))
                    else:
                        _add_face(row[0], row[1], row[2])
    except Exception as e:
        print(f"[MariaDB reload_brain] {e}")
    finally:
        release_connection(conn)

    # 2. Secondary/Fallback: Merge any active faces from SQLite registered_faces
    if os.path.exists(DB_PATH):
        sq_conn = None
        try:
            sq_conn = sqlite3.connect(DB_PATH, timeout=15)
            cursor = sq_conn.cursor()
            try:
                cursor.execute("SELECT name, avg_embedding, emp_id FROM registered_faces WHERE is_active = 1")
                rows = cursor.fetchall()
            except Exception:
                cursor.execute("SELECT name, avg_embedding FROM registered_faces WHERE is_active = 1")
                rows = [(r[0], r[1], None) for r in cursor.fetchall()]
            for name_val, blob_val, emp_id_val in rows:
                _add_face(name_val, blob_val, emp_id_val)
        except Exception as e:
            print(f"[SQLite reload_brain] {e}")
        finally:
            if sq_conn:
                sq_conn.close()

    state["known_names"] = names
    state["known_emp_ids"] = emp_ids
    state["known_embeddings"] = np.array(embs, dtype=np.float32) if embs else None
    _brain_loaded = True
    print(f"AI Brain Ready: {len(names)} faces loaded.")


def ensure_brain_loaded():
    """Lazy-load embeddings once when running under WSGI where __main__ is skipped."""
    if _brain_loaded:
        return
    with _brain_lock:
        if not _brain_loaded:
            reload_brain()



# define folder paths, load environment variables, create required directories, 
# and configure Python to find certain AI-related libraries.


import os      
import sys         #Provides access to system-specific parameters and functions.
from dotenv import load_dotenv  #Loads variables from a .env file.

# Cap native BLAS/OpenMP/ONNX thread pools before numeric or AI libraries load
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NO_ALBUMENTATIONS_UPDATE"):
    os.environ.setdefault(_env_key, "1")

load_dotenv()   #load_dotenv() loads environment variables from a .env file, if one is found.


#Finding the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Defining the project directories
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")


# Defining file and output paths
DB_PATH = os.path.join(DATA_DIR, "mobile_faces.db")
LOG_FILE = os.path.join(DATA_DIR, "mobile_attendance.csv")
AUTO_REPORT_DIR = os.path.join(BASE_DIR, "auto_reports")
ATTENDANCE_IMG_ROOT = os.path.join(BASE_DIR, "attendance")


#Automatically creating directories
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(AUTO_REPORT_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_IMG_ROOT, exist_ok=True)

#Configuring the InsightFace library path
current_dir = os.path.dirname(BASE_DIR)
env_site_packages = os.path.join(current_dir, "insightface_env", "Lib", "site-packages")

#checks directry exist
if os.path.exists(env_site_packages):     #Add the library directory to Python's search path
    sys.path.append(env_site_packages)

    #This creates a list of directories that may contain NVIDIA GPU runtime libraries.
    nvidia_libs = [
        os.path.join(env_site_packages, "nvidia", "cudnn", "bin"),
        os.path.join(env_site_packages, "nvidia", "cublas", "bin"),
        os.path.join(env_site_packages, "nvidia", "cuda_runtime", "bin"),
    ]
    for lib_path in nvidia_libs:
        if os.path.exists(lib_path):
            try: os.add_dll_directory(lib_path)
            except: pass

"""Central paths and constants for the RadGaze-LLM re-implementation."""
import os

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROJECT, "data")
OUT = os.path.join(PROJECT, "outputs")
RESULTS = os.path.join(PROJECT, "results")

# --- raw datasets ---
EGD_ROOT = os.environ.get("EGD_ROOT", "/path/to/eye-gaze-data-for-chest-x-rays-1.0.0")
EGD_SPLIT_CSV = os.path.join(PROJECT, "splits", "egd_split.csv")
MIMIC_REPORTS = os.environ.get("MIMIC_REPORTS", "/path/to/physionet.org/files/mimic-cxr/2.1.0/files")
MIMIC_SPLIT_CSV = os.environ.get("MIMIC_SPLIT_CSV", "/path/to/physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-split.csv.gz")
MIMIC_JPG = os.path.join(os.path.dirname(MIMIC_SPLIT_CSV), "files")   # MIMIC-CXR-JPG images


def mimic_jpg(patient_id, study_id, dicom_id):
    """MIMIC-CXR-JPG path of one image"""
    sid = str(int(patient_id))
    return os.path.join(MIMIC_JPG, f"p{sid[:2]}", f"p{sid}", f"s{int(study_id)}", f"{dicom_id}.jpg")

IU_ROOT = os.environ.get("IU_ROOT", "/path/to/iu_xray")
PVIG_TI_CKPT = os.environ.get("PVIG_TI_CKPT", "/path/to/pvig_ti_78.5.pth.tar")

# --- models ---
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
CLINICALBERT = "emilyalsentzer/Bio_ClinicalBERT"
LLAMA = "meta-llama/Llama-3.2-11B-Vision-Instruct"

CLASSES = ["Normal", "CHF", "Pneumonia"]
CLASS_TEXT = {"Normal": "Normal", "CHF": "CHF (congestive heart failure)", "Pneumonia": "Pneumonia"}

REGIONS = ['Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula', 'Left Lung', 'Right Lung',
           'Left Hilus Pulmonis', 'Right Hilus Pulmonis', 'Heart', 'Aorta', 'Facies Diaphragmatica',
           'Mediastinum', 'Weasand', 'Spine']

LEVELS = ["No sign", "Small possibility", "High possibility", "Definitely"]
LEVEL_PCTS = (50, 75, 90)
REGION_PCT = 75
GP_GRID = 15

SEED = 0

FREQ_PRIOR = {"egd": 0.005, "iu": 0.02}

AP_K = {"egd": 40, "iu": 10}   
RAG_K = 5                      


def p(*parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path



DS_DIR = {"mimx": os.environ.get("MIMX_DIR", os.path.join(DATA, "mimx"))}
if os.environ.get("EGD_DIR"):
    DS_DIR["egd"] = os.environ["EGD_DIR"]
GZ_TAG = os.environ.get("GZ_TAG", "")


def ds_dir(ds):
    return DS_DIR.get(ds, os.path.join(DATA, ds))

GCXR_DIR = "gcxr"  # set by --gdir in 08/09: which G-CXR image folder the LLM reads
IU_TWO_VIEW = False  

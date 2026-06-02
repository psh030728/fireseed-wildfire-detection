import os
import time
from datetime import datetime

import pandas as pd
import joblib
try:
    import tensorflow as tf
    HAVE_TF = True
except ImportError:
    HAVE_TF = False
    print("WARNING: TensorFlow not found. Running with heuristic mode.")
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials
    HAVE_GSPREAD = True
except ImportError:
    HAVE_GSPREAD = False
    print("WARNING: Google Sheets packages not found. Running with demo telemetry.")

# ------------------ Config ------------------
SCOPE = ['https://spreadsheets.google.com/feeds', 'https://www.googleapis.com/auth/drive']
CREDS_FILE = os.getenv('GS_CREDS_FILE')
SPREADSHEET_NAME = os.getenv('GS_SHEET_NAME')
WORKSHEET_NAME = os.getenv('GS_WORKSHEET_NAME', 'Sheet1')

MODEL_FILE = os.getenv('MODEL_FILE')
SCALER_FILE = os.getenv('SCALER_FILE')

NODE_ID = os.getenv('NODE_ID', 'Node-01')
PLACE = os.getenv('NODE_PLACE', 'Test Location')
DEFAULT_LAT = float(os.getenv('DEFAULT_LAT', '37.0'))
DEFAULT_LNG = float(os.getenv('DEFAULT_LNG', '127.0'))

# -------------- Helpers ---------------------
def parse_float(s):
    try:
        if s in (None, "", "NA", "N/A"): 
            return None
        return float(str(s).strip())
    except Exception:
        return None

def parse_timestamp(s: str) -> int:
    """Accepts formats like '06/08/2025 09:38:08' or '2025-08-06 09:38:08'. Returns epoch ms."""
    if not s:
        return int(time.time() * 1000)
    s = s.strip()
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(s, fmt)
            return int(dt.timestamp() * 1000)
        except Exception:
            continue
    return int(time.time() * 1000)

def extract_row_dict(row):
    """
    Expected row format after change:
    [0]=timestamp, [1]=temp, [2]=humid, [3]=tvoc, [4]=lat, [5]=lng, [6]=unused
    """
    ts_ms = parse_timestamp(row[0] if len(row) > 0 else "")
    temp = parse_float(row[1] if len(row) > 1 else None)
    humid = parse_float(row[2] if len(row) > 2 else None)
    tvoc = parse_float(row[3] if len(row) > 3 else None)
    lat = parse_float(row[4] if len(row) > 4 else None)
    lng = parse_float(row[5] if len(row) > 5 else None)

    if lat is None: 
        lat = DEFAULT_LAT
    if lng is None: 
        lng = DEFAULT_LNG

    return dict(ts=ts_ms, temp_c=temp, humid_pct=humid, voc_ppb=tvoc, lat=lat, lng=lng)

# -------------- App -------------------------
app = FastAPI(title="Fireseed Telemetry API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model/scaler once at startup
if HAVE_TF and MODEL_FILE:
    try:
        model = tf.keras.models.load_model(MODEL_FILE)
    except Exception as e:
        print(f"ERROR: Failed to load model {MODEL_FILE}: {e}")
        model = None
else:
    model = None
if SCALER_FILE:
    try:
        scaler = joblib.load(SCALER_FILE)
    except Exception as e:
        print(f"WARNING: Failed to load scaler {SCALER_FILE}: {e}")
        scaler = None
else:
    scaler = None

def get_latest_row_from_sheet():
    if not HAVE_GSPREAD or not CREDS_FILE or not SPREADSHEET_NAME:
        return demo_row()
    try:
        creds = ServiceAccountCredentials.from_json_keyfile_name(CREDS_FILE, SCOPE)
        client = gspread.authorize(creds)
        worksheet = client.open(SPREADSHEET_NAME).worksheet(WORKSHEET_NAME)
        last_row = worksheet.get_all_values()[-1]
        return extract_row_dict(last_row)
    except Exception as e:
        print(f"WARNING: Failed to load Google Sheet data: {e}")
        return demo_row()

def demo_row():
    """Keep the public demo usable without external credentials or hardware."""
    return dict(
        ts=int(time.time() * 1000),
        temp_c=24.0,
        humid_pct=48.0,
        voc_ppb=120.0,
        lat=DEFAULT_LAT,
        lng=DEFAULT_LNG,
    )

def run_inference(temp, humid, tvoc) -> float:
    if model and scaler:
        features = pd.DataFrame([[temp, humid, tvoc]], 
                                 columns=['Temperature[C]', 'Humidity[%]', 'TVOC[ppb]'])
        x = scaler.transform(features)
        prob = float(model.predict(x, verbose=0)[0][0])
        return max(0.0, min(1.0, prob))
    else:
        # Heuristic fallback if TensorFlow is missing or model fails to load
        # Simple fire risk score: T up -> Risk up, H down -> Risk up, V up -> Risk up
        t_score = (temp - 20) / 20.0
        h_score = (80 - humid) / 60.0 # 80% humid is low risk, 20% is high
        v_score = (tvoc / 1000.0)
        score = (t_score + h_score + v_score) / 3.0
        return max(0.0, min(0.95, score)) # Cap at 95% for heuristic

@app.get("/api/telemetry/health")
def api_health():
    return {"ok": True, "node_id": NODE_ID}

@app.get("/api/telemetry/latest")
def api_latest():
    row = get_latest_row_from_sheet()
    prob = run_inference(row['temp_c'], row['humid_pct'], row['voc_ppb'])
    return {
        "node_id": NODE_ID,
        "place": PLACE,
        "ts": row['ts'],
        "temp_c": row['temp_c'],
        "humid_pct": row['humid_pct'],
        "voc_ppb": row['voc_ppb'],
        "lat": row['lat'],
        "lng": row['lng'],
        "wildfire_prob": prob
    }

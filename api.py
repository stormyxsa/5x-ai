from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

# Enable CORS so your index.html can communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load Assets
model = joblib.load('ids_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_cols = ['dur', 'sbytes', 'dbytes', 'sttl', 'dttl']

# 2. Global State for Settings
# Default threshold (Isolation Forest decision_function returns 0.0 as the typical boundary)
# We use this to manually determine an anomaly based on the slider
settings = {
    "threshold": 0.0,
    "is_paused": False
}

@app.get("/predict_batch")
def predict_batch():
    if settings["is_paused"]:
        return {"status": "paused"}

    # Simulate incoming network data
    mock_data = {
        "dur": np.random.uniform(0, 0.5),
        "sbytes": np.random.randint(100, 10000),
        "dbytes": np.random.randint(100, 10000),
        "sttl": np.random.randint(32, 255),
        "dttl": np.random.randint(32, 255)
    }
    
    df = pd.DataFrame([mock_data])
    X_scaled = scaler.transform(df[feature_cols])
    
    # Raw score: lower values are more anomalous
    raw_score = float(model.decision_function(X_scaled)[0])
    
    # We compare against our dynamic threshold
    # As you slide the slider, this boolean will change
    is_anomaly = raw_score < settings["threshold"]
    
    return {
        "is_anomaly": bool(is_anomaly),
        "score": round(raw_score, 4),
        "data": mock_data,
        "current_threshold": settings["threshold"]
    }

@app.post("/update_settings")
async def update_settings(payload: dict = Body(...)):
    """
    Updates the threshold or pause state from the frontend.
    """
    if "sensitivity" in payload:
        # We map 0.01 - 0.20 slider values to a threshold range
        # Note: In IF, smaller decision scores are more 'outlier-ish'
        new_val = float(payload["sensitivity"])
        # Simple mapping: as sensitivity increases, we raise the threshold
        settings["threshold"] = (new_val - 0.05) 
    
    if "is_paused" in payload:
        settings["is_paused"] = payload["is_paused"]
        
    return {"status": "updated", "settings": settings}

if __name__ == "__main__":
    import uvicorn
    print("[*] 5x AI Backend Running...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
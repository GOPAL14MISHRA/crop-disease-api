from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import cv2
import numpy as np
import json
import math
import io
from PIL import Image, ExifTags
from pathlib import Path
import uvicorn

app = FastAPI(
    title="Crop Disease Detection API",
    description="Wavelength-based crop disease detection with GPS coordinate extraction",
    version="1.0.0"
)

# Allow React frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Model ──────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None

def load_model():
    global MODEL
    model_path = Path("models/crop_disease_model_traced.pt")
    if not model_path.exists():
        print("WARNING: Model file not found at models/crop_disease_model_traced.pt")
        return
    try:
        MODEL = torch.jit.load(str(model_path), map_location=DEVICE)
        MODEL.eval()
        print(f"Model loaded on {DEVICE}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.on_event("startup")
async def startup_event():
    load_model()

# ── Spectral Band Simulation ─────────────────────────────────────────────────

def simulate_spectral_bands(img_rgb: np.ndarray) -> dict:
    """Simulate multispectral bands from RGB image."""
    img = img_rgb.astype(np.float32) / 255.0
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]

    # Simulated NIR — healthy leaves reflect NIR strongly
    NIR = np.clip(1.4 * G - 0.6 * R + 0.2 * B, 0, 1)

    # NDVI — core disease index
    NDVI = (NIR - R) / (NIR + R + 1e-8)

    # Red Edge — early stress indicator
    RED_EDGE = np.clip(0.5 * (NIR + R) - 0.3 * B, 0, 1)

    # Thermal proxy — diseased cells lose water and heat up
    THERMAL = np.clip(R - 0.5 * G - 0.3 * B, 0, 1)

    return {
        "R": R, "G": G, "B": B,
        "NIR": NIR,
        "NDVI": NDVI,
        "RED_EDGE": RED_EDGE,
        "THERMAL": THERMAL
    }


def build_multichannel_input(img_rgb: np.ndarray) -> np.ndarray:
    """Build 6-channel spectral tensor for model input."""
    bands = simulate_spectral_bands(img_rgb)
    stack = np.stack([
        bands["R"],
        bands["G"],
        bands["B"],
        bands["NIR"],
        np.clip(bands["NDVI"], -1, 1) * 0.5 + 0.5,
        bands["RED_EDGE"]
    ], axis=0)
    return stack.astype(np.float32)


# ── GPS Utilities ────────────────────────────────────────────────────────────

def get_gps_from_exif(image_bytes: bytes):
    """Extract GPS from drone image EXIF metadata."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        exif_data = img._getexif()
        if not exif_data:
            return None
        gps_info = {}
        for tag, value in exif_data.items():
            tag_name = ExifTags.TAGS.get(tag)
            if tag_name == "GPSInfo":
                for gps_tag, gps_val in value.items():
                    gps_info[ExifTags.GPSTAGS.get(gps_tag)] = gps_val

        def to_degrees(val):
            d, m, s = val
            return float(d) + float(m) / 60 + float(s) / 3600

        lat = to_degrees(gps_info["GPSLatitude"])
        lon = to_degrees(gps_info["GPSLongitude"])
        if gps_info.get("GPSLatitudeRef") == "S":  lat = -lat
        if gps_info.get("GPSLongitudeRef") == "W": lon = -lon
        return lat, lon
    except:
        return None


def pixel_to_gps(px, py, img_w, img_h,
                 center_lat, center_lon,
                 drone_altitude_m=30, fov_degrees=84):
    """Convert pixel coordinates to GPS coordinates."""
    half_fov_rad    = math.radians(fov_degrees / 2)
    ground_width_m  = 2 * drone_altitude_m * math.tan(half_fov_rad)
    ground_height_m = ground_width_m * (img_h / img_w)

    dx_m = (px - img_w / 2) * (ground_width_m  / img_w)
    dy_m = (py - img_h / 2) * (ground_height_m / img_h)

    delta_lat = -dy_m / 111320.0
    delta_lon =  dx_m / (111320.0 * math.cos(math.radians(center_lat)))

    return center_lat + delta_lat, center_lon + delta_lon


# ── Core Inference ───────────────────────────────────────────────────────────

def run_inference(img_rgb: np.ndarray, image_bytes: bytes,
                  drone_lat: float, drone_lon: float,
                  drone_altitude_m: float = 30,
                  threshold: float = 0.5) -> dict:

    H, W = img_rgb.shape[:2]

    # Try GPS from EXIF first
    gps = get_gps_from_exif(image_bytes)
    if gps:
        drone_lat, drone_lon = gps

    bands = simulate_spectral_bands(img_rgb)

    if MODEL is None:
        # Fallback: pure spectral analysis without model
        ndvi_mask    = (bands["NDVI"] < 0.35).astype(np.uint8)
        thermal_mask = (bands["THERMAL"] > 0.25).astype(np.uint8)
        combined     = ((ndvi_mask + thermal_mask) >= 2).astype(np.uint8)
        kernel       = np.ones((5, 5), np.uint8)
        mask_full    = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        mask_full    = cv2.morphologyEx(mask_full, cv2.MORPH_CLOSE, kernel)
    else:
        # Full model inference
        spectral = build_multichannel_input(img_rgb)
        spectral_256 = np.stack([
            cv2.resize(spectral[i], (256, 256)) for i in range(6)
        ], axis=0)
        inp = torch.tensor(spectral_256).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = MODEL(inp)
        pred_mask = (torch.sigmoid(pred) > threshold).squeeze().cpu().numpy()
        mask_full = cv2.resize(pred_mask.astype(np.uint8), (W, H),
                               interpolation=cv2.INTER_NEAREST)

    # Find contours of diseased regions
    contours, _ = cv2.findContours(
        mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    infected_regions = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        lat, lon = pixel_to_gps(
            cx, cy, W, H, drone_lat, drone_lon, drone_altitude_m
        )

        # Severity from NDVI
        region_mask = np.zeros(mask_full.shape, dtype=np.uint8)
        cv2.drawContours(region_mask, [cnt], -1, 1, -1)
        region_ndvi = bands["NDVI"][region_mask == 1]
        ndvi_mean   = float(np.mean(region_ndvi)) if len(region_ndvi) > 0 else 0
        severity    = max(0, min(100, int((0.5 - ndvi_mean) / 0.5 * 100)))

        # Bounding box
        x, y, bw, bh = cv2.boundingRect(cnt)

        infected_regions.append({
            "latitude":     round(lat, 7),
            "longitude":    round(lon, 7),
            "severity_pct": severity,
            "ndvi_mean":    round(ndvi_mean, 3),
            "area_px":      int(area),
            "centroid_px":  [cx, cy],
            "bbox_px":      [x, y, bw, bh],
            "status":       "critical" if severity > 70
                            else "moderate" if severity > 40
                            else "early"
        })

    infected_regions.sort(key=lambda x: x["severity_pct"], reverse=True)

    # Overall field stats
    total_px        = H * W
    diseased_px     = int(mask_full.sum())
    field_severity  = round((diseased_px / total_px) * 100, 2)
    avg_ndvi        = round(float(np.mean(bands["NDVI"])), 3)

    return {
        "drone_gps":        {"lat": drone_lat, "lon": drone_lon},
        "infected_regions": infected_regions,
        "total_regions":    len(infected_regions),
        "field_severity_pct": field_severity,
        "avg_ndvi":         avg_ndvi,
        "image_size":       [W, H],
        "model_used":       "unet_resnet34" if MODEL else "spectral_fallback",
        "spectral_stats": {
            "ndvi_min":  round(float(np.min(bands["NDVI"])), 3),
            "ndvi_max":  round(float(np.max(bands["NDVI"])), 3),
            "ndvi_mean": avg_ndvi,
        }
    }


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "Crop Disease Detection API is running",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE)
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/analyze")
async def analyze_crop(
    image:              UploadFile = File(...),
    drone_lat:          float = Form(28.6139),
    drone_lon:          float = Form(77.2090),
    drone_altitude_m:   float = Form(30.0),
    threshold:          float = Form(0.5)
):
    """
    Analyze a drone crop image and return GPS coordinates of infected regions.

    - **image**: Drone image file (JPG/PNG) — thermal or RGB
    - **drone_lat**: GPS latitude of drone at time of capture
    - **drone_lon**: GPS longitude of drone at time of capture
    - **drone_altitude_m**: Drone altitude in meters (default 30m)
    - **threshold**: Disease detection sensitivity 0-1 (default 0.5)
    """
    # Validate file type
    if image.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(400, "Only JPG/PNG images are supported")

    # Read image
    image_bytes = await image.read()
    nparr   = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(400, "Could not decode image")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    try:
        result = run_inference(
            img_rgb, image_bytes,
            drone_lat, drone_lon,
            drone_altitude_m, threshold
        )
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {str(e)}")


@app.post("/analyze/batch")
async def analyze_batch(
    images:           list[UploadFile] = File(...),
    drone_lat:        float = Form(28.6139),
    drone_lon:        float = Form(77.2090),
    drone_altitude_m: float = Form(30.0),
):
    """Analyze multiple drone images (e.g. a full field survey)."""
    results = []
    for img_file in images:
        image_bytes = await img_file.read()
        nparr   = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        try:
            result = run_inference(
                img_rgb, image_bytes,
                drone_lat, drone_lon, drone_altitude_m
            )
            result["filename"] = img_file.filename
            results.append(result)
        except Exception as e:
            results.append({"filename": img_file.filename, "error": str(e)})

    # Aggregate all GPS points across images
    all_regions = []
    for r in results:
        if "infected_regions" in r:
            all_regions.extend(r["infected_regions"])

    return {
        "images_analyzed": len(results),
        "total_infected_regions": len(all_regions),
        "results": results,
        "all_gps_points": [
            {"lat": r["latitude"], "lon": r["longitude"],
             "severity": r["severity_pct"]}
            for r in all_regions
        ]
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

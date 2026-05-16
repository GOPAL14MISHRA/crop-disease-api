# Crop Disease Detection API

Wavelength-based crop disease detection FastAPI backend.

## Local Setup

```bash
pip install -r requirements.txt

# Place your model files in the models/ folder:
# models/crop_disease_model_traced.pt
# models/crop_disease_checkpoint.pth

python main.py
```

API runs at: http://localhost:8000
Docs at: http://localhost:8000/docs

## Deploy to Railway

1. Push this repo to GitHub
2. Go to railway.app → New Project → Deploy from GitHub
3. Select this repo
4. Add environment variable if needed
5. Railway auto-detects and deploys!

## API Endpoints

### POST /analyze
Upload a single drone image and get GPS coordinates of infected regions.

**Form fields:**
- `image` — JPG/PNG drone image
- `drone_lat` — GPS latitude of drone (float)
- `drone_lon` — GPS longitude of drone (float)
- `drone_altitude_m` — altitude in meters (default: 30)
- `threshold` — detection sensitivity 0-1 (default: 0.5)

**Response:**
```json
{
  "drone_gps": { "lat": 28.6139, "lon": 77.2090 },
  "infected_regions": [
    {
      "latitude": 28.61392,
      "longitude": 77.20903,
      "severity_pct": 78,
      "ndvi_mean": 0.12,
      "status": "critical"
    }
  ],
  "total_regions": 3,
  "field_severity_pct": 12.4,
  "avg_ndvi": 0.41
}
```

### POST /analyze/batch
Upload multiple drone images for full field survey.

### GET /health
Health check endpoint.

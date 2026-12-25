# FasalAI model service

A small FastAPI service that serves the fertilizer recommendation model of
[FasalAI](https://github.com/Umar10o8/Fasal.Ai). It is internal: only the Node.js
backend ([Fasal.Ai-backend](https://github.com/Umar10o8/Fasal.Ai-backend)) calls it,
never the browser.

**Scope today:** one model, fertilizer recommendation. Disease detection and pest
identification are not in this service yet.

## The model

`app/models/fertilizer_rf_model.pkl` is a scikit-learn pipeline (a preprocessor
followed by a Random Forest classifier) that picks one of seven fertilizers:
Compost, DAP, MOP, NPK, SSP, Urea, Zinc Sulphate. It was saved with
scikit-learn 1.8.0, the version pinned in `requirements.txt`; load it with the same
version.

## Run it locally

Python 3.13 (see `.python-version`).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000/health, or http://localhost:8000/docs for the
interactive API page.

| Environment variable | Meaning | Default |
|---|---|---|
| `NODE_BACKEND_URL` | The one origin allowed by CORS | `http://localhost:5000` |
| `PORT` | Port when started with `python -m app.main` | `8000` |

## Endpoints

### `GET /health`

`200` with `{"status": "ok", "fertilizer_model_loaded": true}` when the model is
loaded. `503` with `"status": "degraded"` and an `error` text when it failed to load.

### `POST /predict/fertilizer`

Request body (JSON), all 19 fields required:

| Field | Type | Field | Type |
|---|---|---|---|
| `Soil_pH` | number | `Fertilizer_Used_Last_Season` | number |
| `Soil_Moisture` | number | `Yield_Last_Season` | number |
| `Organic_Carbon` | number | `Soil_Type` | text |
| `Electrical_Conductivity` | number | `Crop_Type` | text |
| `Nitrogen_Level` | whole number | `Crop_Growth_Stage` | text |
| `Phosphorus_Level` | whole number | `Season` | text |
| `Potassium_Level` | whole number | `Irrigation_Type` | text |
| `Temperature` | number | `Previous_Crop` | text |
| `Humidity` | number | `Region` | text |
| `Rainfall` | number | | |

The text fields must be one of the values the model was trained on. A value outside
them is refused with `422` and the list of allowed values, because the model would
otherwise ignore it without saying so.

Example:

```bash
curl -X POST http://localhost:8000/predict/fertilizer \
  -H "Content-Type: application/json" \
  -d '{
    "Soil_pH": 6.2, "Soil_Moisture": 45.0, "Organic_Carbon": 0.8,
    "Electrical_Conductivity": 1.1, "Nitrogen_Level": 55, "Phosphorus_Level": 30,
    "Potassium_Level": 40, "Temperature": 28.5, "Humidity": 78.0, "Rainfall": 1500.0,
    "Fertilizer_Used_Last_Season": 150.0, "Yield_Last_Season": 4.2,
    "Soil_Type": "Clay", "Crop_Type": "Rice", "Crop_Growth_Stage": "Vegetative",
    "Season": "Kharif", "Irrigation_Type": "Canal", "Previous_Crop": "Wheat",
    "Region": "South"
  }'
```

Response:

```json
{
  "recommended_fertilizer": "Urea",
  "top3": [
    { "fertilizer": "Urea", "probability": 0.821 },
    { "fertilizer": "DAP", "probability": 0.132 },
    { "fertilizer": "NPK", "probability": 0.035 }
  ]
}
```

`top3` is the three most likely fertilizers, most likely first.

| Status | Meaning |
|---|---|
| `200` | A recommendation |
| `422` | A field is missing, has the wrong type, or a text value is not one the model knows |
| `503` | The model is not loaded (see `/health`) |
| `500` | The prediction failed |

## Deploying

### Render

`render.yaml` is a Blueprint for a free Render web service.

1. Push this repository with `app/models/fertilizer_rf_model.pkl` included. Do not
   push `.env` or a virtual environment.
2. In Render choose **New → Blueprint**, connect the repository and apply
   `render.yaml`.
3. Open `https://<your-service>.onrender.com/health` and check that
   `fertilizer_model_loaded` is `true`.
4. In the backend's environment variables set `FERTILIZER_ML_SERVICE_URL` to
   `https://<your-service>.onrender.com` (no trailing slash) and redeploy the backend.
   Set `NODE_BACKEND_URL` on this service to the backend's URL.

A free Render service sleeps when idle, so the first request after a pause can be
slow. The backend waits 15 seconds for an answer; open `/health` to wake the service
and try again.

### Railway

`railway.toml` holds the start command and health check for Railway.

## Known limits

- No evaluation results (accuracy, confusion matrix) or training code are kept in
  this repository yet.
- SSP is the class the model recognises least reliably. The web app shows the top
  three fertilizers as a choice when the top probability is under 50%.
- The training data's regions are Central, East, North, South and West, not
  Pakistani provinces or districts.

# FasalAI model service

A small FastAPI service that serves the three models of
[FasalAI](https://github.com/Umar10o8/Fasal.Ai). It is internal: only the Node.js
backend ([Fasal.Ai-backend](https://github.com/Umar10o8/Fasal.Ai-backend)) calls it,
never the browser.

## The models

| Model | File in `app/models/` | What it does | Test result |
|---|---|---|---|
| Fertilizer | `fertilizer_rf_model.pkl` (27 MB) | Picks one of 7 fertilizers from 19 soil, crop and weather values | Accuracy 0.87, macro F1 0.72 |
| Rice disease | `rice_disease_efficientnetb3.keras` (43 MB) | Names the disease on one rice leaf photo: 17 diseases or healthy | Accuracy 0.95, macro F1 0.94 |
| Rice pest | `rice_pest_yolov8l.pt` (84 MB) | Finds and names insects in a photo: 27 rice field species | mAP50 0.73, precision 0.76, recall 0.69 |

Notebooks, reports, confusion matrices and training curves for all three are in
[`training/`](training/).

**Fertilizer.** A scikit-learn pipeline (a preprocessor followed by a Random Forest
classifier) over Compost, DAP, MOP, NPK, SSP, Urea and Zinc Sulphate. Saved with
scikit-learn 1.8.0, the version pinned in `requirements.txt`; load it with the same
version.

**Rice disease.** EfficientNetB3, fine-tuned, input 300 x 300. The file is the
fine-tuned model from training saved again without its optimizer state (106 MB down to
43 MB, same weights, same outputs), which keeps it under GitHub's 100 MB file limit.
It was saved by Keras 3 and is run here with Keras on the PyTorch backend, so
TensorFlow is not needed. Classes, in output order, are in
`app/models/rice_disease_classes.json`. It always answers with one of its 18 classes:
a photo that is not a rice leaf still gets a disease name, usually with low confidence.
Sheath Rot is its weakest class (recall 0.47).

**Rice pest.** YOLOv8 Large (Ultralytics), trained at 1280 px. One photo can return
several insects. One class, *Sirthenea flavipes*, is a beneficial predator, not a pest.

## Run it locally

Python 3.13 (see `.python-version`; 3.14 also works).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Only for the disease and pest models (about 1 GB of packages):
pip install -r requirements-vision.txt --extra-index-url https://download.pytorch.org/whl/cpu
uvicorn app.main:app --port 8000
```

Without the second install, start the service with `MODELS=fertilizer`.

Then open http://localhost:8000/health, or http://localhost:8000/docs for the
interactive API page. Loading all three models takes about 30 seconds.

| Environment variable | Meaning | Default |
|---|---|---|
| `MODELS` | Which models this instance serves, comma separated | `fertilizer,disease,pest` |
| `NODE_BACKEND_URL` | The one origin allowed by CORS | `http://localhost:5000` |
| `PORT` | Port when started with `python -m app.main` | `8000` |
| `PEST_IMG_SIZE` | Side the pest model reads the photo at. Smaller is faster and misses small insects | `1280` |
| `PEST_CONF_THRESHOLD` | Lowest confidence a detection is reported at | `0.25` |
| `PEST_IOU_THRESHOLD` | Overlap above which two boxes count as one insect | `0.45` |
| `PEST_MAX_DET` | Most insects reported for one photo | `100` |
| `LEAF_MIN_PLANT_FRACTION` | Disease scans: least share of leaf-coloured pixels before a photo is flagged as "probably not a leaf" | `0.20` |
| `LEAF_MIN_TEXTURE` | Disease scans: least grey-level variation before a photo is flagged as flat or blank | `3.0` |

## Endpoints

### `GET /health`

`200` when every model in `MODELS` is loaded:

```json
{ "status": "ok", "models": { "fertilizer": "loaded", "disease": "loaded", "pest": "loaded" }, "fertilizer_model_loaded": true }
```

A model left out of `MODELS` shows as `disabled`. If one failed to load, the answer is
`503` with `"status": "degraded"`, that model as `failed` and the reason under
`errors`. The models that did load keep working.

### `GET /classes`

The class names the disease and pest models can return.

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

### `POST /predict/disease`

Multipart form with one field, `file`: a JPEG, PNG or WebP photo of a single rice
leaf, up to 8 MB.

```bash
curl -X POST http://localhost:8000/predict/disease -F "file=@leaf.jpg"
```

```json
{
  "predicted_disease": "Leaf Blast",
  "confidence": 0.9731,
  "top3": [
    { "disease": "Leaf Blast", "probability": 0.9731 },
    { "disease": "Brown Spot", "probability": 0.0142 },
    { "disease": "Narrow Brown Spot", "probability": 0.0061 }
  ],
  "leaf_check": { "plant_fraction": 0.84, "texture": 41.2, "likely_leaf": true }
}
```

About 1 second on a laptop CPU.

### `POST /predict/pest`

Same request as above. Returns every insect found, most confident first. `box` is
`[x1, y1, x2, y2]` as fractions of the photo's width and height, so it can be drawn
at any display size. `summary` is the count per pest.

```json
{
  "count": 2,
  "detections": [
    { "pest": "Scirpophaga incertulas", "confidence": 0.9288, "box": [0.346, 0.0405, 0.4212, 0.2952] },
    { "pest": "Scirpophaga incertulas", "confidence": 0.9268, "box": [0.4623, 0.0481, 0.5202, 0.2827] }
  ],
  "summary": [{ "pest": "Scirpophaga incertulas", "count": 2, "max_confidence": 0.9288 }],
  "image": { "width": 1920, "height": 1125 }
}
```

A photo with no insect the model knows returns `"count": 0`. About 5 seconds on a
laptop CPU at the default 1280 px.

| Status (both photo endpoints) | Meaning |
|---|---|
| `200` | An answer |
| `400` | The file is not a readable image |
| `413` | The file is over 8 MB, or the picture is over 40 megapixels |
| `503` | That model is not loaded on this instance (see `/health`) |
| `500` | The prediction failed |

## Deploying

The fertilizer model fits a free 512 MB instance. The disease and pest models together
need about 2 GB of memory and a build with `requirements-vision.txt`, so they do not
fit Render's free plan. Two ways to run everything:

- **Two services.** Keep the fertilizer service on Render as it is (`MODELS=fertilizer`,
  already set in `render.yaml`) and run a second instance with
  `MODELS=disease,pest` on a host with 2 GB or more. In the backend set
  `FERTILIZER_ML_SERVICE_URL` to the first and `VISION_ML_SERVICE_URL` to the second.
- **One larger service** with all three models; point both backend variables at it, or
  set only `FERTILIZER_ML_SERVICE_URL`.

`Dockerfile` builds an image with all three models for a container host (for example a
Hugging Face Docker Space, which listens on port 7860). It has not been built or run
yet: test it before relying on it.

The backend is on Vercel, where a request may run for a limited time (60 seconds on the
free plan with the function's duration raised, 10 by default). A pest scan takes several
seconds on a small CPU, and the first request after the service has slept takes longer.

### Render

`render.yaml` is a Blueprint for a free Render web service. It serves the fertilizer
model only.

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

- **Fertilizer:** SSP is never predicted correctly on the test set (37 samples, recall
  0.00), and Zinc Sulphate has precision 0.60. The web app shows the top three
  fertilizers as a choice when the top probability is under 50%. The training data's
  regions are Central, East, North, South and West, not Pakistani provinces or
  districts.
- **Rice disease:** rice only, and there is no "not a rice leaf" class, so any photo
  gets a disease name. The web app says so and treats confidence under 60% as a guess.
  Each answer carries `leaf_check` (`plant_fraction`, `texture`, `likely_leaf`), two
  simple picture measurements, not a trained model. It flags documents, screenshots and
  blank or single-colour frames, and the web app then warns that the photo may not be a
  leaf. It does not flag other plants or an insect sitting on a leaf, and its thresholds
  were set without a set of real rice leaf photos, so check them against your own.
- **Rice pest:** recall is 0.69, so about three insects in ten are missed, and the
  training photos are mostly close-ups: a wide shot of a field finds little.
- No automated tests in this repository.

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.images import read_image
from app.schemas import FertilizerInput

MODEL_PATH = Path(__file__).parent / "models" / "fertilizer_rf_model.pkl"
NODE_BACKEND_URL = os.getenv("NODE_BACKEND_URL", "http://localhost:5000")

ALL_MODELS = ("fertilizer", "disease", "pest")
# Which models this instance serves, e.g. MODELS=fertilizer on a host too small for the two
# vision models (they need the packages in requirements-vision.txt and about 2 GB of memory).
MODELS_SET = bool(os.getenv("MODELS", "").strip())
ENABLED = {
    name.strip().lower() for name in os.getenv("MODELS", ",".join(ALL_MODELS)).split(",") if name.strip()
}

state = {"model": None, "categories": {}, "disease": None, "pest": None, "errors": {}}


def encoder_categories(model):
    """Allowed values per text column, read from the pipeline's OneHotEncoder."""
    categories = {}
    for _name, transformer, columns in model.named_steps["preprocessor"].transformers_:
        if hasattr(transformer, "categories_"):
            for column, values in zip(columns, transformer.categories_):
                categories[column] = [str(v) for v in values]
    return categories


def load_fertilizer():
    model = joblib.load(MODEL_PATH)
    state["categories"] = encoder_categories(model)
    state["model"] = model


def load_disease():
    from app.disease import DiseaseModel

    state["disease"] = DiseaseModel()


def load_pest():
    from app.pest import PestModel

    state["pest"] = PestModel()


LOADERS = {"fertilizer": load_fertilizer, "disease": load_disease, "pest": load_pest}
STATE_KEY = {"fertilizer": "model", "disease": "disease", "pest": "pest"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup. A model that fails to load does not stop the others,
    # and the service still starts, so /health can say why.
    for name in ALL_MODELS:
        if name not in ENABLED:
            continue
        try:
            LOADERS[name]()
        except ImportError as exc:
            if MODELS_SET:
                state["errors"][name] = f"{type(exc).__name__}: {exc}"
            else:
                # MODELS was not set and this model's packages (requirements-vision.txt)
                # are not installed: treat it as switched off, not as a failure, so a
                # small host that only installs requirements.txt still reports healthy.
                ENABLED.discard(name)
        except Exception as exc:
            state["errors"][name] = f"{type(exc).__name__}: {exc}"
    yield
    for key in STATE_KEY.values():
        state[key] = None


app = FastAPI(title="Fasal.AI ML Service (internal)", version="0.2.0", lifespan=lifespan)

# Internal service: only the Node backend calls it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[NODE_BACKEND_URL],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    loaded = {name: state[STATE_KEY[name]] is not None for name in ALL_MODELS}
    # Healthy when every model this instance is meant to serve is loaded.
    ok = all(loaded[name] for name in ENABLED)
    body = {
        "status": "ok" if ok else "degraded",
        "models": {name: ("loaded" if loaded[name] else "disabled" if name not in ENABLED else "failed") for name in ALL_MODELS},
        # Kept for clients written before the vision models were added.
        "fertilizer_model_loaded": loaded["fertilizer"],
    }
    if state["errors"]:
        body["errors"] = state["errors"]
    return JSONResponse(status_code=200 if ok else 503, content=body)


@app.post("/predict/fertilizer")
def predict_fertilizer(data: FertilizerInput):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Fertilizer model is not loaded")

    values = data.model_dump()

    # The encoder ignores unknown categories, which would silently skew the prediction.
    errors = [
        {"loc": ["body", column], "msg": f"must be one of: {', '.join(allowed)}"}
        for column, allowed in state["categories"].items()
        if values[column] not in allowed
    ]
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    # Same column order the pipeline was fitted with.
    input_df = pd.DataFrame([values])[list(model.feature_names_in_)]

    try:
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    classes = model.named_steps["classifier"].classes_
    top3_idx = proba.argsort()[::-1][:3]
    top3 = [{"fertilizer": str(classes[i]), "probability": round(float(proba[i]), 3)} for i in top3_idx]

    return {"recommended_fertilizer": str(prediction), "top3": top3}


# The two photo endpoints are plain `def`: FastAPI runs them in a worker thread,
# so a slow prediction does not block /health.


@app.post("/predict/disease")
def predict_disease(file: UploadFile = File(...)):
    """A photo of a rice leaf → the most likely of 18 classes (17 diseases and Healthy)."""
    model = state["disease"]
    if model is None:
        raise HTTPException(status_code=503, detail="Disease model is not loaded")
    image = read_image(file)
    try:
        return model.predict(image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/predict/pest")
def predict_pest(file: UploadFile = File(...)):
    """A photo of insects on rice → every insect found, of 27 kinds, with its box."""
    model = state["pest"]
    if model is None:
        raise HTTPException(status_code=503, detail="Pest model is not loaded")
    image = read_image(file)
    try:
        return model.predict(image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.get("/classes")
def classes():
    """The class names each loaded vision model can return."""
    return {
        "disease": state["disease"].classes if state["disease"] else None,
        "pest": state["pest"].classes if state["pest"] else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), reload=True)

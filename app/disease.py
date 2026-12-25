"""
Rice leaf disease classifier: EfficientNetB3 (Keras 3), 18 classes, 300x300 input.

The model was trained with TensorFlow as the Keras backend; here Keras runs on
PyTorch, which the pest detector needs anyway, so the service carries one deep
learning runtime. Training results: training/rice_disease/.
"""

import json
import os
import threading
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODELS_DIR / "rice_disease_efficientnetb3.keras"
CLASSES_PATH = MODELS_DIR / "rice_disease_classes.json"

# Must match training (the notebook's IMG_SIZE).
IMG_SIZE = (300, 300)


class DiseaseModel:
    def __init__(self):
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import keras  # imported here so the service still starts without the vision packages

        self._model = keras.saving.load_model(MODEL_PATH, compile=False)
        with open(CLASSES_PATH, encoding="utf-8") as f:
            indices = json.load(f)  # {"Bacterial Blight": 0, ...}
        self.classes = [name for name, _ in sorted(indices.items(), key=lambda item: item[1])]
        outputs = self._model.output_shape[-1]
        if outputs != len(self.classes):
            raise ValueError(f"model has {outputs} outputs but {len(self.classes)} class names")
        self._lock = threading.Lock()

    def predict(self, image):
        """`image` is an RGB PIL image. Returns the top class and the three most likely."""
        import numpy as np
        from PIL import Image

        # Raw 0..255 pixels: EfficientNet's own first layers rescale and normalise.
        batch = np.asarray(image.resize(IMG_SIZE, Image.BILINEAR), dtype="float32")[None, ...]
        with self._lock:
            probabilities = np.asarray(self._model.predict(batch, verbose=0))[0]

        order = probabilities.argsort()[::-1][:3]
        top3 = [{"disease": self.classes[i], "probability": round(float(probabilities[i]), 4)} for i in order]
        return {"predicted_disease": top3[0]["disease"], "confidence": top3[0]["probability"], "top3": top3}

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


# A picture counts as "probably not a leaf" when it has very little plant colour or is
# almost one flat colour. These are simple picture checks, not a trained model: they
# catch documents, screenshots, blank or blurred frames, not every non-leaf photo.
LEAF_MIN_PLANT_FRACTION = float(os.getenv("LEAF_MIN_PLANT_FRACTION", "0.20"))
LEAF_MIN_TEXTURE = float(os.getenv("LEAF_MIN_TEXTURE", "3.0"))


def leaf_check(image):
    """`image` is an RGB PIL image. Returns { plant_fraction, texture, likely_leaf }.

    plant_fraction: share of pixels whose colour is that of living or diseased leaf
    tissue (green through yellow to brown, with some saturation and brightness).
    texture: standard deviation of the grey picture, 0 for a single flat colour.
    """
    import numpy as np
    from PIL import Image

    small = image.resize((128, 128), Image.BILINEAR)
    hsv = np.asarray(small.convert("HSV"), dtype="float32")
    hue = hsv[..., 0] * (360.0 / 255.0)
    saturation = hsv[..., 1] / 255.0
    value = hsv[..., 2] / 255.0
    plant = (hue >= 15) & (hue <= 170) & (saturation >= 0.18) & (value >= 0.15)
    plant_fraction = float(plant.mean())
    texture = float(np.asarray(small.convert("L"), dtype="float32").std())
    return {
        "plant_fraction": round(plant_fraction, 3),
        "texture": round(texture, 2),
        "likely_leaf": plant_fraction >= LEAF_MIN_PLANT_FRACTION and texture >= LEAF_MIN_TEXTURE,
    }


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
        return {
            "predicted_disease": top3[0]["disease"],
            "confidence": top3[0]["probability"],
            "top3": top3,
            "leaf_check": leaf_check(image),
        }

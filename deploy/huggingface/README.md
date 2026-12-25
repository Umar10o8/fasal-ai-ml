---
title: FasalAI model service
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# FasalAI model service

FastAPI service behind the FasalAI app. It serves three models on a CPU:

- fertilizer recommendation (random forest),
- rice leaf disease classification (EfficientNetB3, 18 classes),
- rice pest detection (YOLOv8 Large, 27 classes).

It is called by the FasalAI backend, not by browsers. Endpoints: `GET /health`,
`GET /classes`, `POST /predict/fertilizer`, `POST /predict/disease`, `POST /predict/pest`.

This Space is published from the project's model-service repository with
`scripts/deploy_hf_space.py`; edit the code there, not here.

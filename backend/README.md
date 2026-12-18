# Backend

This directory contains the FastAPI application, model and preprocessing
modules, training script, datasets, and model artifacts. See the [main
README](../README.md) for setup and run instructions.

From the project root:

```bash
python -m pip install -r backend/requirements.txt
python -m backend.training.train
uvicorn backend.app.main:app --reload
```

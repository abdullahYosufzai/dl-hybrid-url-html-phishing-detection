# Hybrid Phishing Detector

A full-stack phishing detection application powered by a trained PyTorch
hybrid model. The model analyzes URL character patterns and, when provided,
readable text extracted from HTML. A FastAPI service serves predictions to a
React frontend.

Predictions are model estimates, not a guarantee of website safety. The
application analyzes the URL text and optional HTML submitted by the user; it
does not visit or fetch the submitted website.

## Project structure

```text
compphish_only/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI API and prediction logic
│   │   ├── model.py                # PyTorch model definition
│   │   ├── data.py                 # HTML preprocessing and encoding
│   │   ├── config.py               # Dataset and artifact paths/config
│   │   └── streamlit_app.py        # Optional Streamlit demo
│   ├── training/
│   │   └── train.py                # Model training and evaluation
│   ├── datasets/
│   │   ├── final_hybrid_dataset.csv
│   │   ├── compphish_hybrid.csv
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   ├── artifacts/
│   │   ├── best_model.pt
│   │   └── training and evaluation reports
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── public/
│   │   └── presentation_test_samples.json
│   └── React + Vite application
└── README.md
```

## Requirements

* Python 3.10 or newer
* Node.js 20.19+ or 22.12+
* PyTorch installed for your Python version and target device (CPU or CUDA)

The CSV datasets are large. Training requires sufficient free disk space and
memory to load and preprocess them.

## Install dependencies

Run commands from the project root unless noted otherwise.

### Backend

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch for your platform by following the
[official PyTorch installation instructions](https://pytorch.org/get-started/locally/).
Then install the backend packages:

```bash
python -m pip install -r backend/requirements.txt
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
cd ..
```

By default, the frontend calls the API at `http://127.0.0.1:8000`. Set
`VITE_API_URL` in `frontend/.env` if the backend uses another address.

## Train the model

Ensure `backend/datasets/train.csv`, `val.csv`, and `test.csv` are present. From
the project root, with the backend virtual environment active, run:

```bash
python -m backend.training.train
```

For a quick CPU run, reduce the number of epochs explicitly (for example,
`python -m backend.training.train --epochs 1`). The default remains 12 epochs.

The training script reads the split datasets from `backend/datasets/` and
writes the best checkpoint, metrics, history, and training plot to
`backend/artifacts/`. It selects the model using validation F1 and reports
metrics on the test split after training. Before training, it checks that no
URL is duplicated within or shared between the train, validation, and test
splits. The generated `test_metrics.json` records the test sample count and
row counts for all three splits so the report can be matched to the datasets
used for that run.

In the recovered dataset in this workspace, only 12,611 of 476,048 rows
contain readable HTML after preprocessing. Aggregate metrics therefore mostly
measure URL-only performance; evaluate the HTML-present subset separately
before drawing conclusions about multimodal performance.

Dataset files and model artifacts are excluded from Git because of their
size. If you replace or restore the CSV files, retrain the model so the
checkpoint and evaluation report correspond to those exact splits.

## Presentation test cases

The web page includes a **Presentation test case** selector that fills in
the URL and sanitized HTML for a held-out test example. After analysis, the
page compares the model prediction with the dataset ground-truth label. There
are 50 balanced examples (25 per class), including HTML-present and URL-only
cases. Download the same examples from
[presentation_test_samples.json](frontend/public/presentation_test_samples.json).

## Run the backend

From the project root, activate the backend virtual environment and start
FastAPI:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload
```
Or skip activation and run it directly:
./.venv/bin/python -m uvicorn backend.app.main:app --reload

The API is available at `http://127.0.0.1:8000`. Check model/API readiness at
`http://127.0.0.1:8000/health` and browse the interactive API docs at
`http://127.0.0.1:8000/docs`.
The `GET /project-info` endpoint serves the dataset summary, training history,
and test metrics used by the Project Details panel. These summaries are
refreshed when training completes.

The `POST /predict` endpoint accepts JSON containing a required `url` and an
optional `html` string:

```json
{
  "url": "https://example.com/login",
  "html": "<html><body>Optional page content</body></html>"
}
```

The response includes `prediction` (`Phishing` or `Legitimate`),
`phishing_probability_percentage`, `confidence_message`, `explanation`, and
`html_used`.

## Run the frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

Open the local address printed by Vite (by default
`http://127.0.0.1:5173`). Keep the backend running while using the frontend.
The API CORS allowlist in `backend/app/main.py` includes the default local Vite
addresses.

To build the frontend for production:

```bash
cd frontend
npm run build
```

## Use the application

1. Start the FastAPI backend and the Vite frontend.
2. Open the frontend in your browser.
3. Enter a URL. Paste the page's HTML if available; this is optional.
4. Select **Analyze website**.
5. Review the classification, phishing probability, and explanation.

If no readable HTML is supplied, the model makes a URL-only prediction. The
frontend sends the URL and any pasted HTML to the configured backend; it does
not automatically download the page.

## Optional Streamlit demo

From the project root with backend dependencies installed:

```bash
streamlit run backend/app/streamlit_app.py
```

The React frontend and FastAPI API remain the primary application.
# 1. Project Overview

**Full title:** Hybrid Deep Learning System for Phishing Detection Combining URL and Webpage Content Features

**Academic context:** Master of Artificial Intelligence, Afghan International Islamic University (AIIU), 2026.

This project develops a defensive cybersecurity classifier that learns complementary evidence from a website address and, when available, readable text from its HTML page. A character-level CNN processes the URL, while a separate CNN–BiLSTM branch processes cleaned HTML text; late concatenation fusion combines both representations and an HTML-availability indicator before binary classification. The work is delivered as a trained PyTorch model, an inference and dataset-sampling FastAPI service, a React/Vite interface, and a thesis proposal with supporting literature, methodology, results, and limitations.

**Main research question:** Can a hybrid deep-learning classifier that separately encodes URL character sequences and cleaned webpage text, and then fuses those representations, provide strong phishing detection on a held-out partition of the recovered multi-source dataset?

**Delivered components:** trained hybrid Char-CNN + CNN–BiLSTM model and checkpoint; FastAPI prediction backend; React/Vite frontend; recovered multi-source data splits; training and evaluation reports; dataset split-isolation validation; notebook, literature review, proposal, presentation, and thesis-support materials.

# 2. Problem Statement and Motivation

Phishing detection is difficult because attackers can make both the address and the page appear legitimate. A URL may contain subtle character patterns, misleading subdomains, unusual punctuation, or a deceptively familiar token, yet URL-only analysis cannot show what a landing page claims or requests. Conversely, content-only analysis can miss address-level cues and can be unavailable when JavaScript, remote delivery, access controls, or network restrictions prevent page collection. Email forwarding, browser extensions, or restricted services may also submit only a URL.

URL-only systems ignore landing-page evidence and can be defeated or obscured by newly registered domains and unusual page names. Content-only systems depend on available, usable page text and can miss short URLs, redirects, or clean-looking addresses. Hand-crafted URL or HTML feature tables require extensive manual design and may not generalize to novel combinations of patterns.

The **missing-modality problem** is therefore a first-class requirement: HTML is not always available, clean, or readable. This project represents that condition explicitly with `has_html` = 1 when readable HTML-derived text is available and 0 otherwise. When HTML is missing, the HTML representation is zeroed and the classifier receives only URL evidence plus the availability flag.

A **Char-CNN** is appropriate for URLs because convolution over character embeddings learns local sequences and combinations without a brittle list of manually specified URL rules. The **CNN–BiLSTM** design is appropriate for HTML-derived text because a CNN captures nearby token patterns, while the bidirectional LSTM captures context from both the left and the right. Separate modality-specific encoders preserve the distinct characteristics of URLs and text; late concatenation makes the fusion and branch contributions easier to inspect.

# 3. Research Objectives and Hypotheses

## Main objective

To design, train, evaluate, and demonstrate a hybrid deep-learning system that combines URL character patterns and readable webpage text for binary phishing classification.

## Specific objectives

1. Develop a character-level CNN encoder that represents URL strings directly.
2. Develop an HTML-text CNN–BiLSTM encoder that represents local and contextual text patterns.
3. Fuse both learned representations with an HTML-availability indicator using concatenation and a dense binary classifier.
4. Support URL-only inference when HTML is absent.
5. Evaluate the model with accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix on the held-out test partition.
6. Deliver the model through FastAPI and a React/Vite interface.
7. Document the architecture, preprocessing, experiment, limitations, and future validation work.

## Hypotheses

- **H1:** A hybrid model combining URL character features and HTML text features will achieve higher discriminative performance, particularly F1 and ROC-AUC, than a URL-only baseline trained and evaluated on the same splits. **Status: not yet tested**; controlled URL-only and HTML-only ablations remain required.
- **H2:** An explicit HTML-availability indicator will allow the model to produce usable predictions when webpage content is missing. **Status: implementation and inference path verified; comparative performance not yet tested**. The aggregate test score is dominated by URL-only samples, so it does not establish the incremental value of HTML.
- **H3:** The system can be packaged as a lightweight CPU-runnable research prototype with practical inference latency. **Status: not yet tested/verified**; checkpoint and system design exist, but CPU latency and throughput measurement remain planned.

# 4. Literature Context (short)

The thesis proposal and literature review cover ten core studies:

| Study | Role in the literature |
|---|---|
| HTMLPhish (Opara, Wei, Chen, 2020) | Demonstrates end-to-end CNN learning from raw HTML and reveals temporal drift and operational cost concerns. |
| WebPhish (Opara, Chen, Wei, 2023) | Closest precedent for URL-and-HTML fusion; uses raw URL characters and HTML sequences, but through a shared convolutional stack and without an explicit missing-HTML mechanism. |
| Yoon, Buu, and Kim (2024) | Combines URL and HTML DOM graph evidence using GCN and transformer-style fusion, showing the value of page structure but at higher complexity. |
| MultiText-LP (Çolhak et al., 2024) | Concatenates title, content, and structured HTML representations, but does not include URL-character input. |
| Wang, Khan, White, and Beloff (2025) | Studies federated, role-aware URL/HTML/image learning and modality availability under distributed settings. |
| PhishGuard (Nguyen, Vo, and Doan, 2026) | Demonstrates an application-oriented staged URL-and-HTML system, rather than one jointly trained fused representation. |
| Dam et al. (2026) | Shows a strong URL-only operational detector and emphasizes edge/cloud deployment, caching, and latency. |
| Kavya and Sumathi (2026) | Uses multi-view graph models, visual/layout data, temporal controls, and ablations; demonstrates stronger evaluation practice but greater computational cost. |
| Lakshmi et al. (2026) | Neuro-symbolic multimodal detection using cross-attention, symbolic rules, robustness, and explanation components. |
| PhishSSL (Li et al., 2025) | Uses self-supervised contrastive learning over engineered URL/HTML/external features for label-efficient detection. |

## Main gaps

- **G1 — Missing modalities:** Most models assume HTML or all modalities are available and rarely define URL-only fallback.
- **G2 — Joint raw-sequence learning:** Shared stacks, staged pipelines, and engineered feature tables do not always preserve separate, modality-specific encoders.
- **G3 — Fusion evidence:** Complex fusion is often not compared fairly with simple concatenation on identical splits.
- **G4 — Computational cost:** Graphs, visual rendering, large encoders, and external services can be too expensive for a lightweight prototype.
- **G5 — Prototype availability:** Few studies release a jointly trained checkpoint, prediction service, and interface together.
- **G6 — Comparability and robustness:** Datasets, balances, periods, domains, and protocols differ, while ablation and temporal controls are incomplete.

## Gap-to-project mapping

| Gap | What this project implements |
|---|---|
| G1 | Explicit `has_html` flag, zero HTML vector on missing input, and URL-only inference |
| G2 | Separate Char-CNN URL encoder and CNN–BiLSTM HTML encoder |
| G3 | Late concatenation fusion and a dense head, making planned branch ablations straightforward |
| G4 | Compact character CNN and single-layer bidirectional LSTM designed for CPU or modest GPU use |
| G5 | Trained checkpoint, FastAPI API, React interface, datasets, reports, and reproducible notebook |
| G6 | Recovered train/validation/test partitions checked for duplicate URLs and source-row completeness; temporal/domain evaluation remains future work |

# 5. Dataset

The active training data is `backend/datasets/final_hybrid_dataset.csv`, a
balanced 476,048-row dataset with records from six sources: CompPhish,
LegitPhish, OpenPhish, PhiUSIIL, PhishTank, and Tranco. The train, validation,
and test CSVs form an exact row-content partition of this file.
`compphish_hybrid.csv` is also present in the datasets directory but is not
read by the current training script.

## Cleaning and preparation

- Each row must have a non-empty URL and a binary label (`0` = legitimate,
  `1` = phishing); the HTML field may be empty.
- HTML is cleaned by removing script, style, noscript, and template elements,
  then extracting visible text and normalizing whitespace.
- Empty HTML is not grounds for dropping a row: URL-only input is an
  intentional part of the model.
- The training pipeline rejects duplicate URLs within or across the splits.
- An audit of the recovered files found no duplicate URLs or split overlap,
  and confirmed that every row in `final_hybrid_dataset.csv` appears exactly
  once across train, validation, and test.

## Final dataset counts

| Partition | Total | Legitimate (0) | Phishing (1) | Rows with readable HTML |
|---|---:|---:|---:|---:|
| Train | 333,233 | 166,617 | 166,616 | 8,858 |
| Validation | 71,409 | 35,704 | 35,705 | 1,879 |
| Test | 71,406 | 35,703 | 35,703 | 1,874 |
| **Total** | **476,048** | **238,024** | **238,024** | **12,611** |

The split is approximately 70% training, 15% validation, and 15% testing.
Only 2.65% of rows produce readable HTML after preprocessing, so the aggregate
test score mostly measures URL-only performance. The HTML-present test subset
has not yet been evaluated separately.

Overall source counts are CompPhish 14,685; LegitPhish 63,215; OpenPhish
22,204; PhiUSIIL 232,809; PhishTank 47,223; and Tranco 95,912. Source
families occur in all three splits; this is not a source-held-out or temporal
evaluation.

## Columns

Every main split has exactly these columns:

| Column | Meaning |
|---|---|
| `url` | URL text processed as a character sequence |
| `html` | Associated raw HTML |
| `label` | 0 = legitimate, 1 = phishing |
| `source` | Source identifier; one of the six source datasets listed above |

## Preprocessing rules

- `BeautifulSoup(html[:20000], "html.parser")` removes script, style, noscript, and template elements, extracts visible text, and normalizes whitespace.
- HTML is first limited to **20,000 raw characters**; its encoded text is then limited to **384 tokens**.
- URL input is limited to **256 characters**.
- HTML lowercasing and tokenization use a word/punctuation pattern.
- URL and HTML vocabularies are built **only from the training split**.
- The HTML vocabulary is capped at 30,000 entries and retains tokens with minimum frequency 2.
- Padding is ID 0 and unknown characters/tokens are ID 1.

## File locations

- `backend/datasets/final_hybrid_dataset.csv` — source for the active splits
- `backend/datasets/train.csv`
- `backend/datasets/val.csv`
- `backend/datasets/test.csv`
- `backend/datasets/compphish_hybrid.csv` — retained local dataset, not used by the current training script

Dataset CSVs are excluded from Git because of their size; keep independent
backups of recovered data files.

# 6. Model Architecture

The model produces one logit for the positive class (phishing).

## 6.1 URL Branch — Character-level CNN

- Character embedding dimension: **48**
- Character vocabulary: **106 entries** in the current saved checkpoint
- Conv1d configuration:
  - first convolution: kernel size 3, padding 1, 96 output channels;
  - ReLU;
  - second convolution: kernel size 5, padding 2, 96 output channels;
  - ReLU.
- Pooling: global max pooling over the URL sequence.
- URL representation: **96-dimensional vector**.

The character CNN is intended to learn compact patterns such as punctuation combinations, abnormal subdomain structure, homoglyph-like character choices, and text fragments such as “login,” “secure-,” or “verify” without a fixed hand-written rule list. URLs longer than 256 characters are truncated.

## 6.2 HTML Branch — CNN + BiLSTM

- Token embedding dimension: **96**
- HTML vocabulary: **28,744 entries** in the current saved checkpoint
- CNN: Conv1d over token embeddings, kernel size 5, padding 2, **128 output channels**, followed by ReLU.
- Bidirectional LSTM: 96 hidden units in the forward direction and 96 in the backward direction, processing the convolved sequence.
- The output of the forward and backward directions is combined conceptually to provide **192 dimensions**.
- Packing and padding masks ensure that padded positions do not define sequence context.
- Masked max-pooling over valid HTML positions produces the HTML vector:
  - missing or padded positions are excluded;
  - the pooled vector is 192-d.
- Encoded HTML is truncated to 384 tokens.

The CNN learns local token and punctuation patterns, while the BiLSTM adds left-context and right-context information. Masked pooling makes sequences of different lengths into a fixed-size representation.

## 6.3 Fusion and Classification

The fusion representation is:

\[
z = [z_{\text{URL}} \ || \ z_{\text{HTML}} \ || \ h]
\]

- URL vector: 96-d
- HTML vector: 192-d
- `has_html`: 1 or 0
- fused vector: **289-d**

The classifier contains a dense 128-unit ReLU layer, dropout (0.35), a second dropout, and a single output unit. Training uses `BCEWithLogitsLoss`, which combines sigmoid and binary cross-entropy in a numerically stable form. The 0.5 sigmoid threshold defines the phishing/legitimate label.

For URL-only inference, the backend sets `has_html = 0`, creates a zero HTML vector inside the model, and still supplies the learned URL vector. The availability flag tells the classifier that page text was missing; the model does not silently treat missing HTML as ordinary text.

The model skips HTML CNN–BiLSTM computation for samples marked as missing
HTML. This preserves the zero-vector behavior while avoiding computation on
padded HTML inputs.

# 7. Training Setup

- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.00001
- Loss: `BCEWithLogitsLoss`
- Epochs: 12 by default; the current recovered-data run used 1 epoch via `--epochs 1` because this environment has no CUDA GPU.
- Batch size: 128
- Seed: 42
- Dropout: 0.35
- Decision threshold: 0.5
- Vocabulary construction: training split only
- Checkpoint selection: highest validation F1
- Test evaluation: performed once after restoring the selected checkpoint

The training script initializes random number generators, chooses CUDA when
available and otherwise CPU, creates train/validation/test loaders, checks
split isolation, builds the checkpoint, and saves metrics and plots. In the
current one-epoch run, train accuracy was 97.53%, validation accuracy was
98.06%, and validation F1 was 0.98029. The full 12-epoch configuration remains
available for a longer run or a GPU-equipped system.

## Device and artifacts

- Current checkpoint training is compatible with CPU and CUDA.
- The system saves its checkpoint and reports in `backend/artifacts/`:
  - `best_model.pt`
  - `test_metrics.json`
  - `training_history.json`
  - `training_curves.png`

# 8. Experimental Results

The current saved report is for the model trained for one epoch on the
recovered train split and evaluated on all 71,406 rows in the held-out test
split:

| Metric | Result |
|---|---:|
| Accuracy | 98.23% |
| Precision | 99.79% |
| Recall | 96.67% |
| F1 | 98.21% |
| ROC-AUC | 99.62% |

Confusion matrix:

|  | Predicted legitimate | Predicted phishing |
|---|---:|---:|
| Actual legitimate | TN = 35,630 | FP = 73 |
| Actual phishing | FN = 1,188 | TP = 34,515 |

Of 71,406 test records, 70,145 are correct (35,630 + 34,515), 73 legitimate
pages trigger false phishing alerts, and 1,188 phishing pages are missed. The
current `test_metrics.json` also records the exact test sample count and row
counts for all three splits.

In practice:

- accuracy summarizes overall correct classification;
- precision means that 99.79% of pages flagged as phishing are actually phishing;
- recall means that 96.67% of phishing pages are detected;
- F1 balances the false-positive/false-negative trade-off;
- ROC-AUC 99.62% indicates strong ranking discrimination across thresholds, not a guarantee at every operating condition.

**Scope note:** this is a one-epoch run on one randomly partitioned,
multi-source dataset. Because only 1,874 test rows contain readable HTML, the
aggregate score is not evidence that the HTML branch improves over a URL-only
baseline. URL-only and HTML-only ablations, HTML-present subgroup results,
repeated-seed intervals, external datasets, temporal/source-held-out splits,
and latency measurements remain outstanding. These results supersede the
earlier 2,203-row CompPhish report for the current recovered dataset; do not
combine the two reports.

# 9. Backend

The backend uses **FastAPI**, **PyTorch**, **BeautifulSoup**, Pydantic, and Uvicorn.

## Main modules

| Module | Role |
|---|---|
| `backend/app/config.py` | Project, dataset, artifact, and training configuration |
| `backend/app/data.py` | HTML cleaning, tokenization, vocabularies, URL/HTML encoding, and PyTorch dataset |
| `backend/app/model.py` | URL Char-CNN, HTML CNN–BiLSTM, missing-modality handling, and late-fusion classifier |
| `backend/training/train.py` | Training loops, validation-based checkpoint selection, test evaluation, history, and plots |
| `backend/app/main.py` | FastAPI lifespan, model loading, request/response schemas, CORS, `/predict`, `/samples`, `/health`, and demo samples |
| `backend/app/streamlit_app.py` | Optional Streamlit demonstration interface |

## API endpoints

- `POST /predict`: accepts required `url` and optional `html`; returns `prediction`, `phishing_probability_percentage`, `confidence_message`, `explanation`, and `html_used`.
- `GET /samples`: returns 20 balanced readable test samples, 10 legitimate and 10 phishing, plus previews and class distribution.
- `GET /project-info`: returns the dataset summary, training history, and test metrics generated by the latest training run for the frontend details panel.
- `GET /health`: returns `{"status": "ok"}` after the checkpoint is loaded, or HTTP 503 before model readiness.
- Interactive API documentation is available at `/docs`.

## Inference preprocessing

Inference reuses the checkpoint’s URL vocabulary, HTML vocabulary, URL length, raw HTML character limit, and HTML token length. HTML is cleaned with the same BeautifulSoup and whitespace rules used by training. URL characters are encoded with the checkpoint vocabulary, and HTML tokens use unknown-ID handling for unseen terms.

**Important:** the system does not fetch, visit, or render remote pages. It only receives and analyzes URL text and HTML explicitly supplied by the user or API caller.

# 10. Frontend

The frontend uses **React 18** and **Vite 7**.

## Main UI pieces

- Website URL input
- Optional HTML textarea
- “Analyze website” button
- Loading, validation, and API error states
- Result card showing phishing/legitimate prediction, probability percentage, confidence message, and explanation
- Two-signal side panel explaining URL and page-content roles
- Project Details dialog

The Project Details panel loads its dataset summary, training history, and
test metrics from `/project-info`. It displays split and class counts,
readable-HTML coverage, source counts, the confusion matrix, and training
curves; balanced readable test examples are loaded from `/samples`.

The scanner also includes a selector for 50 balanced held-out presentation
examples from `frontend/public/presentation_test_samples.json`. It fills
the URL and sanitized HTML fields and compares the prediction to the
dataset label.

The frontend uses `VITE_API_URL`, defaulting to `http://127.0.0.1:8000`. It submits JSON to `/predict` and fetches `/samples` for the details dialog. The backend CORS configuration permits the default Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`.

# 11. Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── main.py
│   │   ├── model.py
│   │   └── streamlit_app.py
│   ├── training/
│   │   └── train.py
│   ├── datasets/
│   │   ├── final_hybrid_dataset.csv
│   │   ├── compphish_hybrid.csv
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   ├── artifacts/
│   │   ├── best_model.pt
│   │   ├── dataset_summary.json
│   │   ├── test_metrics.json
│   │   ├── training_history.json
│   │   └── training_curves.png
│   ├── tests/
│   │   ├── test_data.py
│   │   └── test_model.py
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── public/
│   │   └── presentation_test_samples.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── ProjectDetails.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── .env.example
│   └── package.json
├── Hybrid_Phishing_Detection_Project.ipynb
├── old_Hybrid_Phishing_Detection_Project.ipynb
├── Literature_Review_Chapter.md
├── Presentation_Content.md
├── paper/
│   ├── Phishing_Detection_Paper.tex
│   ├── Phishing_Detection_Paper_IEEE.tex
│   └── new/
├── AIIU_Master_Thesis_Proposal_FINAL (2).docx
├── README.md
└── PROJECT_INFORMATION.md
```

## Run training

From the project root:

```bash
python -m pip install -r backend/requirements.txt
python -m backend.training.train
```

The script reads the three CSV splits and writes the best checkpoint and reports to `backend/artifacts/`.
Use `python -m backend.training.train --epochs 1` for a one-epoch CPU run;
without the option, training uses the configured default of 12 epochs.

## Start the API

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload
```

Default address: `http://127.0.0.1:8000`.

## Start the frontend

In a second terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Default address: `http://127.0.0.1:5173`.

## Open the notebook

```bash
jupyter notebook Hybrid_Phishing_Detection_Project.ipynb
```

The notebook may still contain results from an earlier dataset. For the
recovered split currently used by training, use
`backend/artifacts/test_metrics.json` as the active evaluation report; do not
mix it with the older thesis-proposal results.

# 12. Thesis Proposal Alignment

The thesis proposal and current implementation agree on:

- the project title and dual-branch Char-CNN + CNN–BiLSTM architecture;
- URL, HTML, and binary-label inputs with missing-HTML fallback;
- 256-character URL and 384-token HTML limits;
- Adam, batch size 128, learning rate 0.001, weight decay 0.00001, and seed 42;
- validation-F1 checkpoint selection;
- the 0.5 classification threshold;
- the missing-modality and end-to-end prototype scope.

The recovered active dataset is now a 476,048-row, six-source dataset rather
than the earlier 14,685-row CompPhish-only dataset described by the proposal.
The proposal's counts and metrics therefore describe an earlier experiment
and must not be presented as the results of the current recovered-data run.

## Implemented

- preprocessing and train-only vocabularies;
- both neural branches;
- late concatenation fusion;
- `has_html` handling;
- URL-only fallback behavior;
- configurable training pipeline (12 epochs by default, with `--epochs` override);
- duplicate-URL and split-overlap checks before training;
- skip of HTML-encoder work for samples without HTML;
- checkpoint and metrics;
- FastAPI and React prototype;
- balanced demo sample endpoint.

## Still planned

- URL-only and HTML-only ablations, including H1;
- withheld-Html evaluation of missing-modality behavior, including H2;
- CPU and GPU latency/throughput measurement, including H3;
- repeated-seed averages and confidence intervals;
- temporal, domain-disjoint, and external-corpus evaluation;
- threshold calibration and operating-point analysis;
- adversarial URL/HTML testing;
- larger-scale robustness and drift studies.

# 13. Limitations and Future Work

Current limitations include:

- no recorded URL-only or HTML-only ablation, so the incremental contribution of each branch is untested;
- URL-only inference path smoke-tested, but no held-out URL-only baseline or HTML-present subgroup metrics;
- no latency measurement, despite CPU-oriented design;
- no repeated training seeds or uncertainty intervals;
- no established temporal, domain-disjoint, or cross-corpus result;
- no protection against adversarial homoglyphs, obfuscated HTML, cloaking, or dynamic rendering;
- readable-text extraction excludes scripts, styles, layout, images, screenshots, and JavaScript behavior;
- only 2.65% of recovered rows have readable HTML after preprocessing, so aggregate metrics are dominated by URL-only cases;
- exact URL duplicates and split overlaps were checked for the active partitions; near-duplicate URLs and domain-level split isolation remain unchecked;
- public dataset provenance, collection dates, and split-generation details are not fully established in the project files;
- false positives can disrupt legitimate access, while false negatives expose users to phishing.

Priority future work is to run controlled ablations, withheld-Html tests, temporal and domain evaluations, repeated-seed tests, calibration and threshold studies, adversarial mutation tests, and reproducible latency/throughput benchmarks. The work should also examine confidence calibration and dataset drift before any real security deployment.

# 14. Ethical Notes

- The project uses publicly available/secondary labelled data and does not collect human participants or credentials.
- The prototype is for research and educational use, not a commercial or evidence-grade anti-phishing product.
- It does not interact with live phishing services or fetch submitted websites.
- Predictions are risk estimates and must not replace human judgment, browser protections, or established organizational controls.
- False positives and false negatives have asymmetric operational consequences.
- Bias from dataset geography, brands, languages, collection period, and source balance may affect generalization.
- Dataset licensing, URL provenance, access controls, and responsible cybersecurity use should be preserved when distributing or extending the system.

# 15. Quick Reference Card

| Item | Reference |
|---|---|
| Architecture | Char-CNN (URL) + CNN–BiLSTM (HTML) + late concatenation + has_html |
| URL representation | 96-d; 48-d embeddings; Conv1d kernels 3 and 5 |
| HTML representation | 192-d; 96-d embeddings; Conv1d kernel 5 + bidirectional LSTM 96 units each direction |
| Active dataset | 476,048 rows from six sources; balanced 238,024/238,024 |
| Split sizes | Train 333,233; validation 71,409; test 71,406 |
| Readable HTML | 12,611 rows (2.65%); test split: 1,874 |
| Training run | 1 epoch; default is 12; validation F1 98.03% |
| Test accuracy | 98.23% |
| Test precision | 99.79% |
| Test recall | 96.67% |
| Test F1 | 98.21% |
| Test ROC-AUC | 99.62% |
| Confusion matrix | TN 35,630; FP 73; FN 1,188; TP 34,515 |
| Model checkpoint | `backend/artifacts/best_model.pt` |
| Metrics/report | `backend/artifacts/test_metrics.json` |
| Training history | `backend/artifacts/training_history.json` |
| Training | `python -m backend.training.train` (12 epochs) or `--epochs 1` |
| API | `uvicorn backend.app.main:app --reload` |
| Frontend | `cd frontend && npm run dev` |
| Demo URL | `http://127.0.0.1:5173` |
| API URL | `http://127.0.0.1:8000` |

**Document status:** refreshed for the recovered-data implementation on
2026-12-26. The thesis proposal retains earlier CompPhish-only counts and
metrics and should be updated separately before final submission.

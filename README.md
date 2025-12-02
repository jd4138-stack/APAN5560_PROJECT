APAN5560_PROJECT - Synthetic Supply Chain Risk Generator

This repository contains the final project for APAN 5560: a system that uses Generative AI to create synthetic, high-risk supply chain events and short natural-language explanations.

The goal is to help organizations stress-test their risk models when real-world data contains few examples of rare disruptions (delays, equipment failures, severe shortages).

The project includes:
- A FastAPI service (Dockerized) that generates synthetic events via a REST API.
- A VAE-based structural model for numeric features.
- A fine-tuned small language model (SLM) for textual "risk explanations".
- Notebooks that train the models and evaluate synthetic vs real data.

------------------------------------------------------------
1. Project Overview
------------------------------------------------------------

Problem
-------
Real supply chain datasets often contain:
- Clean, well-structured operational data; but
- Very few examples of rare, high-impact disruptions (extreme delays, equipment failures, severe shortages).

This makes it hard to:
- Evaluate how predictive models behave under stress.
- Test monitoring / alerting systems for extreme scenarios.

Approach
--------
We use the Kaggle dataset "Multi-Modal Data for Supply Chain Risk Management", stored as:

  data/raw/supply_chain_risk_dataset.csv

We then build:

1) Structural Generator (VAE)
   - A Variational Autoencoder is trained on numeric features:
     - temperature
     - humidity
     - vibration_level
     - stock_quantity
     - supplier_rating
   - It learns the joint distribution of these features and can sample new, plausible records.

2) Text Narrator (SLM)
   - A small language model (e.g., DistilGPT2) is fine-tuned using:
     - Numeric features
     - The dataset's textual logs (system_log_message) and manual risk labels
   - Given a synthetic numeric event (and risk label), the SLM generates a short explanation such as:
     "Warning threshold exceeded (Estimated risk score: 0.87.)"

3) Unified Generator Service
   - A FastAPI service combines both models to generate synthetic events:
     - Structured data (numeric features, risk type, risk score)
     - A natural-language explanation

------------------------------------------------------------
2. Repository Structure
------------------------------------------------------------

APAN5560_PROJECT/
  app/
    main.py                  # FastAPI app + endpoints
    config.py                # Paths, feature columns, config
    schemas.py               # Pydantic models (SyntheticEvent, requests)
    services/
      generator.py           # SyntheticRiskGeneratorService
    models/
      structural_model.py    # VAE + StructuralGenerator wrapper
      text_model.py          # TextNarrator (HF SLM + fallback)
  data/
    raw/
      supply_chain_risk_dataset.csv   # Kaggle dataset (not necessarily committed)
    synthetic/
      synthetic_risk_events.csv       # (optional) Generated synthetic dataset
  models/
    structural_model.pt      # Trained VAE weights
    text_model/              # Fine-tuned SLM + tokenizer
  notebooks/
    01_train_models.ipynb    # Train VAE + SLM
    02_evaluate_synthetic_vs_real.ipynb # Evaluation / proof of utility
  Dockerfile
  pyproject.toml
  uv.lock                    # (optional) uv lockfile
  README.md

------------------------------------------------------------
3. Setup
------------------------------------------------------------

Requirements
------------
- Python 3.11
- uv for dependency and environment management
- Docker (optional, for containerized deployment)

Install dependencies
--------------------
From the project root:

  uv sync

Test the environment:

  uv run python -c "import fastapi, torch, transformers; print('OK')"

------------------------------------------------------------
4. Training the Models
------------------------------------------------------------

You have two options:
- Use the pre-trained models in models/ (if committed).
- Or train them yourself using the notebooks.

4.1. VAE + SLM Training
------------------------
Start Jupyter Lab from the uv environment:

  uv run jupyter lab

Then open:

  notebooks/01_train_models.ipynb

This notebook:
1) Loads data/raw/supply_chain_risk_dataset.csv.
2) Trains a VAE on the numeric feature columns (FEATURE_COLUMNS).
3) Saves the trained VAE to models/structural_model.pt.
4) Builds training prompts from features + system_log_message (and labels).
5) Fine-tunes a small language model (e.g., DistilGPT2) using Hugging Face Trainer.
6) Saves the SLM + tokenizer to models/text_model/.

After running this notebook, the FastAPI app will automatically load:
- models/structural_model.pt in StructuralGenerator
- models/text_model/ in TextNarrator

------------------------------------------------------------
5. Running the API Locally (without Docker)
------------------------------------------------------------

Run the FastAPI app via uv:

  uv run uvicorn app.main:app --reload

The app will be available at:
- OpenAPI docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Key Endpoints
-------------

GET /health
- Simple health check.
- Response: { "status": "ok" }

POST /generate
- Generate synthetic supply chain risk events.

Example request body:

{
  "n_records": 10,
  "risk_type": null,
  "min_risk_score": 0.5,
  "as_csv": false
}

- n_records: number of events to generate (int)
- risk_type (optional): "delay", "equipment_failure", or "supply_shortage"
- min_risk_score (optional): only keep samples with risk_score >= min_risk_score
- as_csv: if true, returns a CSV string instead of JSON records

------------------------------------------------------------
6. Generating a Synthetic Dataset
------------------------------------------------------------

To produce a standalone synthetic dataset (e.g., >=1000 high-risk events), you can run:

from app import config
from app.services.generator import SyntheticRiskGeneratorService
import pandas as pd

gen = SyntheticRiskGeneratorService(
    device=config.DEVICE,
    structural_model_path=str(config.STRUCTURAL_MODEL_PATH),
    text_model_dir=str(config.TEXT_MODEL_DIR),
)

events = gen.generate_events(n_records=1000, min_risk_score=0.5)
df_synth = pd.DataFrame([e.dict() for e in events])
df_synth.to_csv("data/synthetic/synthetic_risk_events.csv", index=False)

This file can be used as:
- A stress-test dataset for other models.
- Part of the deliverables for the course.

------------------------------------------------------------
7. Evaluation: Synthetic vs Real (Proof of Utility)
------------------------------------------------------------

Open:

  notebooks/02_evaluate_synthetic_vs_real.ipynb

This notebook:
1) Loads the real Kaggle dataset from data/raw/.
2) Defines a supervised task: predict manual_risk_label (0/1/2) from the numeric features.
3) Splits into train/test (e.g., 80/20).
4) Generates a large synthetic dataset using SyntheticRiskGeneratorService.
5) Bins synthetic risk_score into discrete risk levels (0/1/2) and trains:
   - Model A (Synthetic-only): trained on synthetic data only; tested on real.
   - Model B (Real-only): trained on real data only; tested on real.
   - Model C (Real + Synthetic): trained on real + synthetic; tested on real.
6) Reports standard classification metrics (accuracy, precision, recall, F1).

Typical findings (your exact numbers may vary):
- Synthetic-only: performs poorly on real data (domain gap).
- Real-only: good baseline (e.g., ~92% accuracy).
- Real + Synthetic: slight improvement over real-only (e.g., ~93% accuracy), indicating that synthetic data can augment real data without harming performance.

------------------------------------------------------------
8. Docker Usage
------------------------------------------------------------

To run the API in a container:

  docker build -t apan5560_project .
  docker run -p 8000:8000 apan5560_project

Then visit:
- http://localhost:8000/docs to access the API docs inside the container.

------------------------------------------------------------
9. Limitations and Future Work
------------------------------------------------------------

- The VAE decoder outputs are not fully calibrated to the original units and distributions; we apply simple clamping and rescaling to keep values realistic.
- The fine-tuned SLM is relatively small and trained on a limited corpus (system_log_message), so explanations are short and somewhat repetitive.
- Synthetic-only classifiers do not yet generalize well to real data, highlighting the domain gap between generated and real distributions.

Possible extensions:
- Add conditional generation (e.g., condition the VAE on risk level).
- Use more advanced architectures (conditional VAEs, diffusion models).
- Incorporate more multimodal information (social media text, weather, news) into both the structural and text models.

------------------------------------------------------------
10. License
------------------------------------------------------------

This project is released under the MIT License. See LICENSE (or adjust this section if you change the license).

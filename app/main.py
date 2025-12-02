# app/main.py
from io import StringIO

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from app import config
from app.schemas import GenerateRequest, GenerateResponse
from app.services.generator import SyntheticRiskGeneratorService


app = FastAPI(
    title="Supply Chain Synthetic Risk API",
    description=(
        "Generates synthetic high-risk supply chain events based on multi-modal data "
        "and provides short natural-language explanations for each event."
    ),
    version="0.1.0",
)

# CORS configuration if you later add a frontend dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize generator service (in real code you may want lazy loading / startup event)
generator_service = SyntheticRiskGeneratorService(
    device=config.DEVICE,
    structural_model_path=str(config.STRUCTURAL_MODEL_PATH),
    text_model_dir=str(config.TEXT_MODEL_DIR),
)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if request.n_records <= 0:
        raise HTTPException(status_code=400, detail="n_records must be positive.")

    try:
        events = generator_service.generate_events(
            n_records=request.n_records,
            risk_type=request.risk_type,
            min_risk_score=request.min_risk_score,
        )
    except FileNotFoundError as e:
        # If models are required but missing, you can surface a clear message
        raise HTTPException(
            status_code=500,
            detail=f"Model artifacts not found: {e}",
        )

    if request.as_csv:
        # Convert to CSV for users who want a synthetic dataset dump
        df = pd.DataFrame([e.dict() for e in events])
        csv_buf = StringIO()
        df.to_csv(csv_buf, index=False)
        csv_str = csv_buf.getvalue()
        # Return raw CSV string while still including JSON structure in schema response
        return Response(content=csv_str, media_type="text/csv")

    return GenerateResponse(records=events, n_records=len(events), as_csv=False)

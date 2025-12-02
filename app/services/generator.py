# app/services/generator.py
from datetime import datetime, timedelta
from typing import List, Optional, Literal

from app.models.structural_model import StructuralGenerator, StructuralModelConfig
from app.models.text_model import TextNarrator, TextModelConfig
from app.schemas import SyntheticEvent


class SyntheticRiskGeneratorService:
    def __init__(self, device: str, structural_model_path: str, text_model_dir: str):
        self.structural_model = StructuralGenerator(
            StructuralModelConfig(device=device)
        )
        self.text_model = TextNarrator(
            TextModelConfig(model_dir=text_model_dir, device=device)
        )

    def generate_events(
        self,
        n_records: int,
        risk_type: Optional[Literal["delay", "equipment_failure", "supply_shortage"]] = None,
        min_risk_score: Optional[float] = None,
    ) -> List[SyntheticEvent]:
        batch = self.structural_model.generate_batch(
            n_records=n_records,
            risk_type=risk_type,
            min_risk_score=min_risk_score,
        )

        explanations = self.text_model.generate_explanations(batch)

        now = datetime.utcnow()
        events: List[SyntheticEvent] = []
        num = len(batch["risk_score"])

        for idx in range(num):
            ts = now - timedelta(minutes=idx)

            # Raw values from the model
            temp = float(batch["temperature"][idx])
            hum = float(batch["humidity"][idx])
            vib = float(batch["vibration_level"][idx])
            stock = int(batch["stock_quantity"][idx])
            rating = float(batch["supplier_rating"][idx])

            # ---- Clamp / clean values to make them realistic ----
            # Temperature in a plausible °C range
            temp = max(-20.0, min(60.0, temp))

            # Humidity as percentage 0–100
            hum = max(0.0, min(100.0, hum))

            # Vibration level: no negative values
            vib = max(0.0, vib)

            # Stock quantity: no negative inventory
            stock = max(0, stock)

            # Supplier rating: keep between 1 and 5
            rating = max(1.0, min(5.0, rating))
            # ------------------------------------------------------

            events.append(
                SyntheticEvent(
                    event_id=idx,
                    timestamp=ts,
                    temperature=temp,
                    humidity=hum,
                    vibration_level=vib,
                    stock_quantity=stock,
                    supplier_rating=rating,
                    risk_type=str(batch["risk_type"][idx]),
                    risk_score=float(batch["risk_score"][idx]),
                    predicted_disruption=str(batch["risk_type"][idx]),
                    explanation=explanations[idx],
                )
            )

        return events

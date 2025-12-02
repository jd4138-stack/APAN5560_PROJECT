# app/models/text_model.py
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np

from app import config

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


@dataclass
class TextModelConfig:
    model_dir: str
    device: str = "cpu"


class TextNarrator:
    """
    Wrapper around your fine-tuned SLM.
    - If HF model is available & found at TEXT_MODEL_DIR, it will be used.
    - Otherwise, falls back to simple heuristic templates (so API still works).
    """

    def __init__(self, config: TextModelConfig):
        self.config = config
        self.device = config.device
        self.use_hf = False

        if HF_AVAILABLE:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(config.model_dir)
                self.model = AutoModelForCausalLM.from_pretrained(config.model_dir)
                self.model.to(self.device)
                self.model.eval()
                self.use_hf = True
                print(f"[TextNarrator] Loaded HF model from {config.model_dir}")
            except Exception as e:
                print(f"[TextNarrator] Could not load HF model: {e}. Using heuristic templates.")
        else:
            print("[TextNarrator] transformers not installed. Using heuristic templates.")

    # --------- HF-based generation ----------
    def _generate_hf(self, batch: Dict[str, Any]) -> List[str]:
        prompts = []
        temps = batch["temperature"]
        hums = batch["humidity"]
        vibs = batch["vibration_level"]
        stocks = batch["stock_quantity"]
        ratings = batch["supplier_rating"]
        risk_types = batch["risk_type"]
        risk_scores = batch["risk_score"]

        for t, h, v, s, r, rt, rs in zip(temps, hums, vibs, stocks, ratings, risk_types, risk_scores):
            # Turn numeric features into a compact prompt
            feature_str = (
                f"temperature={t:.1f}, humidity={h:.1f}, vibration={v:.2f}, "
                f"stock={int(s)}, supplier_rating={r:.2f}, risk_type={rt}, risk_score={rs:.2f}"
            )
            prompt = (
                "Given the following supply chain event features, generate a brief explanation of the disruption.\n"
                f"Features: {feature_str}\n"
                "Explanation:"
            )
            prompts.append(prompt)

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
            )

        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        explanations: List[str] = []
        for prompt, full_text, rs in zip(prompts, decoded, risk_scores):
            # Strip the prompt part, keep only the generated continuation
            if full_text.startswith(prompt):
                gen = full_text[len(prompt):].strip()
            else:
                gen = full_text.strip()
            if not gen:
                gen = "A potential supply chain disruption occurred due to abnormal operating conditions."
            gen += f" (Estimated risk score: {rs:.2f}.)"
            explanations.append(gen)

        return explanations

    # --------- Heuristic fallback ----------
    def _generate_heuristic(self, batch: Dict[str, Any]) -> List[str]:
        explanations = []
        temp = batch["temperature"]
        hum = batch["humidity"]
        vib = batch["vibration_level"]
        stock = batch["stock_quantity"]
        rating = batch["supplier_rating"]
        risk_type = batch["risk_type"]
        risk_score = batch["risk_score"]

        for t, h, v, s, r, rt, rs in zip(temp, hum, vib, stock, rating, risk_type, risk_score):
            if rt == "delay":
                if v > 1.0:
                    reason = (
                        "High vibration levels triggered an unscheduled maintenance check, "
                        "causing a shipment delay."
                    )
                elif h > 80:
                    reason = (
                        "Extreme humidity slowed handling operations and led to a significant delay."
                    )
                else:
                    reason = (
                        "Unexpected congestion on the route caused a delay in delivery."
                    )
            elif rt == "equipment_failure":
                if t > 30:
                    reason = (
                        "Elevated temperature caused overheating and a temporary equipment shutdown."
                    )
                else:
                    reason = (
                        "Sensor anomalies indicated a mechanical fault, leading to equipment failure."
                    )
            else:  # supply_shortage
                if s < 50:
                    reason = (
                        "Low on-hand stock and slow replenishment from a low-rated supplier caused a shortage."
                    )
                else:
                    reason = (
                        "Sudden spike in demand exceeded planned inventory levels and caused a stockout."
                    )

            reason += f" (Estimated risk score: {rs:.2f}.)"
            explanations.append(reason)

        return explanations

    def generate_explanations(self, batch: Dict[str, Any]) -> List[str]:
        if self.use_hf:
            return self._generate_hf(batch)
        return self._generate_heuristic(batch)

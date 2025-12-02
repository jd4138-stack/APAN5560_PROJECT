# app/models/structural_model.py
from dataclasses import dataclass
from typing import Optional, Literal, Dict, Any, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from app import config


@dataclass
class StructuralModelConfig:
    device: str = "cpu"
    input_dim: int = len(config.FEATURE_COLUMNS)
    latent_dim: int = 8
    hidden_dim: int = 32


class VAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor):
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class StructuralGenerator:
    """
    Wraps the trained VAE and provides a generate_batch() method.
    If model weights are missing, falls back to simple np.random sampling.
    """

    def __init__(self, cfg: StructuralModelConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.vae = VAE(
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
        ).to(self.device)

        self._loaded = False
        try:
            state_dict = torch.load(
                config.STRUCTURAL_MODEL_PATH, map_location=self.device
            )
            self.vae.load_state_dict(state_dict)
            self.vae.eval()
            self._loaded = True
            print(f"[StructuralGenerator] Loaded VAE from {config.STRUCTURAL_MODEL_PATH}")
        except FileNotFoundError:
            print("[StructuralGenerator] WARNING: VAE weights not found. Using fallback random generator.")
        except Exception as e:
            print(f"[StructuralGenerator] ERROR loading VAE: {e}. Using fallback random generator.")

    def _fallback_generate(
        self,
        n_records: int,
        risk_type: Optional[Literal["delay", "equipment_failure", "supply_shortage"]] = None,
        min_risk_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        # Simple fallback similar to previous stub
        temperature = np.random.normal(loc=25, scale=5, size=n_records)
        humidity = np.random.uniform(30, 90, size=n_records)
        vibration_level = np.random.normal(loc=0.5, scale=0.2, size=n_records).clip(0, 5)
        stock_quantity = np.random.poisson(lam=200, size=n_records).clip(0, None)
        supplier_rating = np.random.uniform(1, 5, size=n_records)

        risk_score = np.random.beta(a=5, b=2, size=n_records)

        if min_risk_score is not None:
            mask = risk_score >= min_risk_score
            if mask.sum() > 0:
                temperature = temperature[mask]
                humidity = humidity[mask]
                vibration_level = vibration_level[mask]
                stock_quantity = stock_quantity[mask]
                supplier_rating = supplier_rating[mask]
                risk_score = risk_score[mask]

        if risk_type is None:
            risk_types = np.random.choice(
                ["delay", "equipment_failure", "supply_shortage"],
                size=risk_score.shape[0],
                p=[0.5, 0.2, 0.3],
            )
        else:
            risk_types = np.array([risk_type] * risk_score.shape[0])

        return {
            "temperature": temperature,
            "humidity": humidity,
            "vibration_level": vibration_level,
            "stock_quantity": stock_quantity,
            "supplier_rating": supplier_rating,
            "risk_score": risk_score,
            "risk_type": risk_types,
        }

    def generate_batch(
        self,
        n_records: int,
        risk_type: Optional[Literal["delay", "equipment_failure", "supply_shortage"]] = None,
        min_risk_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self._loaded:
            return self._fallback_generate(n_records, risk_type, min_risk_score)

        self.vae.eval()
        with torch.no_grad():
            z = torch.randn(n_records, self.cfg.latent_dim, device=self.device)
            recon = self.vae.decode(z)  # shape [n_records, input_dim]
            recon = recon.cpu().numpy()

        # For now, assume recon columns correspond to FEATURE_COLUMNS order
        cols = config.FEATURE_COLUMNS
        data: Dict[str, np.ndarray] = {}
        for i, col in enumerate(cols):
            data[col] = recon[:, i]

        # Basic risk_score from one of the features, normalized to [0, 1]
        vals = data[cols[0]]  # e.g. temperature
        range_val = np.ptp(vals)  # np.ptp replaces ndarray.ptp in NumPy 2.0+

        if range_val < 1e-6:
            # Avoid divide-by-zero if all values are (almost) the same
            normalized = np.zeros_like(vals)
        else:
            normalized = (vals - vals.min()) / (range_val + 1e-6)

        risk_score = np.clip(normalized, 0, 1)


        if min_risk_score is not None:
            mask = risk_score >= min_risk_score
            if mask.sum() > 0:
                for k in data:
                    data[k] = data[k][mask]
                risk_score = risk_score[mask]

        if risk_type is None:
            risk_types = np.random.choice(
                ["delay", "equipment_failure", "supply_shortage"],
                size=risk_score.shape[0],
                p=[0.5, 0.2, 0.3],
            )
        else:
            risk_types = np.array([risk_type] * risk_score.shape[0])

        data["risk_score"] = risk_score
        data["risk_type"] = risk_types

        return data


# ---- Optional: dataset + training helper for the VAE (used in notebook/script) ----

class FeatureDataset(Dataset):
    def __init__(self, array: np.ndarray):
        self.x = torch.from_numpy(array).float()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx]

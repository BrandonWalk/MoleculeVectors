"""Aqueous solubility (logS) prediction for the SMILES vectors app.

Loads the atom-level transformer ensemble trained in the sibling
`solubility_prediction` repo (notebook 04) and runs it in NumPy, so the app
needs no PyTorch. Architecture and featurisation are copied from that
notebook; `verify()` checks this implementation against the ensemble
predictions the notebook saved, so any drift is caught rather than assumed.

Predictions are logS: log10 of aqueous solubility in mol/L, as in AqSolDB.
A test RMSE near 0.95 logS means a prediction is typically within about one
log unit, so treat it as a rough guide, not a measurement.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem

REPO = Path(__file__).resolve().parent / "solubility_prediction"
CHECKPOINT = REPO / "models" / "transformer_ensemble.pkl"
NB04_PREDICTIONS = REPO / "results" / "tables" / "test_predictions_nb04.csv"

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Na", "Si"]
MAX_DIST = 7          # buckets 0..7; bucket 8 means "different fragment"


# --- featurisation (from 04_transformer.ipynb) ---

def one_hot(value, choices):
    vec = [0.0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else -1] = 1.0
    return vec


def atom_features(atom):
    return (
        one_hot(atom.GetSymbol(), ELEMENTS)
        + one_hot(atom.GetDegree(), [0, 1, 2, 3, 4])
        + one_hot(atom.GetFormalCharge(), [-1, 0, 1])
        + one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def featurise(mol):
    """Molecule -> (atom features, bond-path distance buckets)."""
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    d = Chem.GetDistanceMatrix(mol)
    d = np.where(d > 1e6, MAX_DIST + 1, np.minimum(d, MAX_DIST)).astype(np.int64)
    return x, d


# --- forward pass in NumPy (mirrors AtomTransformer) ---

def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)              # biased, as torch.nn.LayerNorm
    return (x - mu) / np.sqrt(var + eps) * w + b


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _forward(p, x, dist, n_heads):
    """One molecule through one ensemble member. Returns (logS_std_units, per_atom)."""
    n = x.shape[0]
    h = x @ p["embed.weight"].T + p["embed.bias"]
    dim = h.shape[1]
    head_dim = dim // n_heads

    # (heads, n, n) attention bias from topological distance buckets
    bias = p["dist_bias.weight"][dist].transpose(2, 0, 1)

    for i in range(len([k for k in p if k.endswith(".norm1.weight")])):
        z = _layer_norm(h, p[f"layers.{i}.norm1.weight"], p[f"layers.{i}.norm1.bias"])
        qkv = z @ p[f"layers.{i}.attn.in_proj_weight"].T + p[f"layers.{i}.attn.in_proj_bias"]
        q, k, v = (t.reshape(n, n_heads, head_dim).transpose(1, 0, 2)
                   for t in np.split(qkv, 3, axis=1))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(head_dim) + bias
        out = _softmax(scores) @ v                      # (heads, n, head_dim)
        out = out.transpose(1, 0, 2).reshape(n, dim)
        h = h + out @ p[f"layers.{i}.attn.out_proj.weight"].T + p[f"layers.{i}.attn.out_proj.bias"]

        f = _layer_norm(h, p[f"layers.{i}.norm2.weight"], p[f"layers.{i}.norm2.bias"])
        f = np.maximum(f @ p[f"layers.{i}.ffn.0.weight"].T + p[f"layers.{i}.ffn.0.bias"], 0)
        h = h + f @ p[f"layers.{i}.ffn.3.weight"].T + p[f"layers.{i}.ffn.3.bias"]

    h = _layer_norm(h, p["norm.weight"], p["norm.bias"])
    c = np.maximum(h @ p["contrib.0.weight"].T + p["contrib.0.bias"], 0)
    per_atom = (c @ p["contrib.2.weight"].T + p["contrib.2.bias"]).squeeze(-1)
    return float(p["intercept"][0] + per_atom.sum()), per_atom


# --- loading ---

_ALLOWED = {("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
            ("numpy", "dtype"), ("numpy", "ndarray"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "_reconstruct")}


class _ArraysOnly(pickle.Unpickler):
    """The checkpoint holds only numpy arrays; refuse anything that would run code."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}; refusing to load")


@dataclass
class Prediction:
    smiles: str
    logS: float             # ensemble mean, log10(mol/L)
    spread: float           # std across the 5 members; a population-level band only
    per_atom: np.ndarray    # member-mean per-atom contribution, in logS units

    @property
    def mol_per_L(self) -> float:
        return float(10.0 ** self.logS)

    @property
    def mg_per_L(self) -> float | None:
        mol = Chem.MolFromSmiles(self.smiles)
        if mol is None:
            return None
        from rdkit.Chem import Descriptors
        return self.mol_per_L * Descriptors.MolWt(mol) * 1000.0


class SolubilityModel:
    def __init__(self, members, config, y_mean, y_std):
        self.members = members
        self.config = config
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)
        self.n_heads = int(config["n_heads"])

    def __len__(self):
        return len(self.members)

    def predict(self, smiles: str) -> Prediction | None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        x, dist = featurise(mol)
        preds, atoms = [], []
        for p in self.members:
            value, per_atom = _forward(p, x, dist, self.n_heads)
            preds.append(value * self.y_std + self.y_mean)
            atoms.append(per_atom * self.y_std)
        return Prediction(smiles, float(np.mean(preds)), float(np.std(preds)),
                          np.mean(atoms, axis=0))

    def logS(self, smiles: str) -> float | None:
        out = self.predict(smiles)
        return None if out is None else out.logS


@lru_cache(maxsize=1)
def load_model(path=CHECKPOINT) -> SolubilityModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No solubility checkpoint at {path}. Pull the solubility_prediction "
            "repo, or run its notebooks/04_transformer.ipynb to write one."
        )
    with open(path, "rb") as fh:
        ckpt = _ArraysOnly(fh).load()
    cfg = ckpt["config"]
    if list(cfg["elements"]) != ELEMENTS:
        raise ValueError("checkpoint element list differs from this module's")
    members = [{k: np.asarray(v, dtype=np.float32) for k, v in state.items()}
               for state in ckpt["weights"]]
    n_feat = members[0]["embed.weight"].shape[1]
    if n_feat != int(cfg["n_atom_features"]):
        raise ValueError("checkpoint atom-feature width is inconsistent")
    return SolubilityModel(members, cfg, ckpt["y_mean"], ckpt["y_std"])


def verify(n=250, tol=0.02):
    """Check this NumPy implementation against notebook 04's saved predictions."""
    import pandas as pd
    model = load_model()
    df = pd.read_csv(NB04_PREDICTIONS).head(n)
    mine = np.array([model.predict(s).logS for s in df["Drug"]])
    theirs = df["pred_transformer_ens"].to_numpy()
    gap = float(np.abs(mine - theirs).max())
    return {"n": len(df), "max_abs_diff": gap, "ok": gap < tol,
            "rmse_vs_notebook": float(np.sqrt(np.mean((mine - theirs) ** 2)))}


if __name__ == "__main__":
    print(verify())

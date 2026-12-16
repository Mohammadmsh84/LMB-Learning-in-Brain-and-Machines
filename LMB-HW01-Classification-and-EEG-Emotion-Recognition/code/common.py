"""Shared deterministic paths, figures, metrics and JSON serialization."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 1996
COLORS = ["#176B87", "#E78D3A", "#7E5CAD", "#3D9270"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 190,
                     "axes.prop_cycle": plt.cycler(color=COLORS)})
def json_default(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x).__name__)
def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=json_default), encoding="utf-8")
def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
def binary_metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, labels=[0, 1], average="macro",
                                  zero_division=0),
            "f1_malignant": f1_score(y, pred, pos_label=0, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1])}
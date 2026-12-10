"""
Estrae i soli pesi della rete dai checkpoint di training dei modelli della tesi,
per pubblicarli nella Release di GitHub.

Un checkpoint di training (60-130 MB) contiene anche replay buffer, stato
dell'ottimizzatore e target network: servono per riprendere un training, non
per valutare. Il file prodotto qui (models/<model_id>.weights.pt) contiene solo
lo state_dict della rete e pesa pochi MB.

Uso (strumento per chi mantiene la repo, richiede i risultati originali in results/):
    python scripts/export_weights.py --results-dir results --out-dir models
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from registry import THESIS_CHECKPOINTS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for model_id, rel_path in THESIS_CHECKPOINTS.items():
        src = os.path.join(args.results_dir, rel_path)
        checkpoint = torch.load(src, map_location="cpu", weights_only=False)
        out = os.path.join(args.out_dir, f"{model_id}.weights.pt")
        torch.save({
            "model_state_dict": checkpoint["model_state_dict"],
            "model_class": checkpoint.get("model_class"),
            "model_id": model_id,
        }, out)
        size_mb = os.path.getsize(out) / 1e6
        print(f"[OK] {model_id:<26} <- {rel_path:<52} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

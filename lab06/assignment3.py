"""Assignment 3: sweep quantization configs against one unquantized model.

    python3 assignment3.py
"""

from __future__ import annotations

import json
from pathlib import Path

from quantize import sweep_precisions
from tensors import load_model, materialise_samples


def main() -> int:
    model_spec = load_model(Path("model.json"))
    activations = materialise_samples(
        layer="conv3",
        width=40,
        count=32,
        seed=model_spec["seed"] + 100,
    )
    model = {
        "name": model_spec["name"],
        "tensors": model_spec["tensors"],
        "activations": activations,
    }
    configs = [
        {"label": "FP32 Baseline", "precision": "fp32"},
        {"label": "FP16", "precision": "fp16"},
        {
            "label": "INT8 Per-Tensor (All)",
            "precision": "int8",
            "granularity": "per_tensor",
            "symmetric": False,
            "clip": "minmax",
            "calibration": "all",
        },
        {
            "label": "INT8 Per-Channel (All)",
            "precision": "int8",
            "granularity": "per_channel",
            "symmetric": True,
            "clip": "minmax",
            "calibration": "all",
        },
        {
            "label": "INT8 Per-Channel (Class 0 Only)",
            "precision": "int8",
            "granularity": "per_channel",
            "symmetric": True,
            "clip": "minmax",
            "calibration": "one_class",
        },
    ]
    rows = sweep_precisions(model, configs)
    out = {
        "model": model["name"],
        "configurations": list(rows),
    }
    Path("assignment3_results.json").write_text(json.dumps(out, indent=2) + "\n")
    for row in rows:
        print(
            f"{row['label']:<32} bits={row['effective_bits']:<6} "
            f"w_err={row['weight_error']:.6f} act_err={row['activation_error']:.6f}"
        )
    print("Wrote assignment3_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

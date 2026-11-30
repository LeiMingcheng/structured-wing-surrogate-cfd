"""Predict and correct the FSB–HM-FNO field for a supplied structured wing grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from NK_resume.solver.mpi_env import build_mpi_env, resolve_mpi_launcher
from surrogate3d.data.cabin_frame import transform_model_batch
from surrogate3d.models.fsb_inference import load_wing_model, predict_wing
from surrogate3d.nk_resume.structured_state import StructuredStateLayout


def _read_batch(grid: Path, case: dict, inputs: dict, device: torch.device) -> dict:
    if inputs["sample"] != case["prediction_sample"]:
        raise ValueError("The model inputs and the wing case have different sample IDs")
    layout = StructuredStateLayout.from_cgns(grid)
    blocks = {}
    for item in inputs["block_catalog"]:
        index, name = int(item["block_index"]), item["block_name"]
        cg_index = layout.block_names.index(name)
        shape = layout.block_shapes[cg_index]
        if tuple(item["cell_shape_ijk"]) != shape or case["block_names"][str(index)] != name:
            raise ValueError(f"CGNS block layout differs for {name}")
        mask = layout.block_id == cg_index
        xyz = layout.coords[mask].astype(np.float32)
        ijk = layout.ijk[mask].astype(np.float32) / np.maximum(np.asarray(shape) - 1, 1).astype(np.float32)
        coords = np.concatenate((xyz, ijk), axis=1).reshape(*shape, 6).transpose(3, 0, 1, 2)
        blocks[index] = {
            "coords": torch.from_numpy(np.ascontiguousarray(coords))[None],
            "block_name": name,
        }
    if len(layout.block_names) != len(blocks):
        raise ValueError("The model input catalog must include each CGNS block once")
    conditions = case["conditions"]
    source = {
        "geometry": torch.tensor([inputs["geometry"]], dtype=torch.float32),
        "flow_conditions": torch.tensor([[conditions[key] for key in
            ("mach", "angle_of_attack_deg", "reynolds_number")]], dtype=torch.float32),
        "blocks": blocks,
    }
    batch = transform_model_batch(source, [inputs["frame"]])
    for block in batch["blocks"].values():
        block["coords"] = block["coords"].to(device)
    for key in ("geometry", "flow_conditions"):
        batch[key] = batch[key].to(device)
    return batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Extracted DLR-F6 case directory")
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Directory with the eight inference shards")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--mpi-launcher", default="auto")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args(argv)
    if args.ranks < 1:
        parser.error("--ranks must be positive")

    case_dir = args.case.resolve(strict=True)
    grid = (case_dir / "native-grid.cgns").resolve(strict=True)
    case_path = case_dir / "case.json"
    case = json.loads(case_path.read_text())
    inputs = json.loads(args.model_inputs.read_text())
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    batch = _read_batch(grid, case, inputs, device)
    start = time.monotonic()
    model, normalizer, fsb = load_wing_model(
        checkpoint, inputs["block_catalog"], batch["geometry"].shape[-1],
    )
    model.to(device)
    normalizer.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    loaded = time.monotonic()
    fields = predict_wing(model, normalizer, fsb, batch, inputs["frame"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.monotonic() - loaded
    arrays = {f"prediction_{index}": field[0].cpu().numpy() for index, field in fields.items()}
    for name, field in arrays.items():
        if not np.isfinite(field).all() or field[0].min() <= 0 or field[4].min() <= 0:
            raise ValueError(f"Invalid density, pressure or nonfinite state in {name}")
    prediction = output / "prediction.npz"
    np.savez(prediction, **arrays)
    summary = {
        "sample": inputs["sample"],
        "cells": sum(field[0].size for field in arrays.values()),
        "blocks": len(arrays),
        "forward_timesteps": fsb["inference_timesteps"][:-1],
        "model_load_seconds": loaded - start,
        "forward_seconds": forward_seconds,
    }
    (output / "prediction.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    del model, normalizer, fields, batch
    if args.predict_only:
        return 0
    env = build_mpi_env(1, output / "mpi")
    launcher = resolve_mpi_launcher(args.mpi_launcher)
    command = [
        *launcher, "-n", str(args.ranks), sys.executable, "-m",
        "surrogate3d.nk_resume.paper_wing_worker", str(grid), str(case_path),
        str(prediction), str(output),
    ]
    subprocess.run(command, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

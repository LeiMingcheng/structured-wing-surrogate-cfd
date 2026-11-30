"""MPI worker for the wing example's continuous ADflow ANK–NK correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from mpi4py import MPI

from NK_resume.solver.adflow_runtime import ensure_adflow_runtime_on_path
from surrogate3d.nk_resume.structured_state import DistributedADflowStateMap, StructuredStateLayout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "case", "prediction", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ensure_adflow_runtime_on_path()
    from adflow import ADFLOW
    from baseclasses import AeroProblem

    comm = MPI.COMM_WORLD
    case = json.loads(args.case.read_text())
    conditions = case["conditions"]
    force = case["force_reference"]
    target = 1e-6
    options = dict(
        gridFile=str(args.grid), outputDirectory=str(args.output),
        monitorVariables=["cpu", "resrho", "cl", "cd", "cmz", "resturb"],
        equationType="RANS", useANKSolver=True, useNKSolver=True, useDissContinuation=False,
        MGCycle="sg", MGStartLevel=1, L2Convergence=target, L2ConvergenceRel=1e-16,
        nCycles=3000, nCyclesCoarse=500, NKSwitchTol=1e-5, NKJacobianLag=3,
        NKUseEW=True, NKADPC=True, NKLinearSolveTol=0.3, NKSubspaceSize=60,
        NKInnerPreconIts=1, NKOuterPreconIts=1, NKPCILUFill=2,
        ANKSecondOrdSwitchTol=3e-5, ANKCoupledSwitchTol=1e-16, ANKUseTurbDADI=True,
        ANKUseFullVisc=False, ANKCFLLimit=20000.0, ANKASMOverlap=1, nSubiterTurb=3,
        ANKNSubiterTurb=1, CFLCoarse=0.5, dissipationLumpingParameter=2.0,
    )
    solver = ADFLOW(comm=comm, options=options)
    x_ref, y_ref, z_ref = force["moment_center"]
    problem = AeroProblem(
        name="wing", mach=conditions["mach"], alpha=conditions["angle_of_attack_deg"],
        reynolds=conditions["reynolds_number"], reynoldsLength=1.0,
        T=conditions["temperature_kelvin"], areaRef=force["area_ref"], chordRef=force["chord_ref"],
        xRef=x_ref, yRef=y_ref, zRef=z_ref, evalFuncs=["cl", "cd", "cmz"],
    )
    solver.setAeroProblem(problem, releaseAdjointMemory=True)
    freestream = np.asarray(solver.getStates()).copy()
    layout = StructuredStateLayout.from_cgns(args.grid)
    mapping = DistributedADflowStateMap(solver, layout, comm)
    names = {int(index): name for index, name in case["block_names"].items()}
    with np.load(args.prediction, allow_pickle=False) as fields:
        initial = layout.flatten_blocks({i: fields[f"prediction_{i}"] for i in names}, names)
    mapping.inject(solver, problem, initial)
    recovered = mapping.extract(solver)
    if comm.rank == 0:
        np.testing.assert_allclose(recovered, initial, rtol=1e-12, atol=1e-8)
    del recovered, initial
    comm.Barrier()
    start = time.monotonic()
    solver(problem, writeSolution=False)
    seconds = comm.allreduce(time.monotonic() - start, op=MPI.MAX)
    history = {str(key): np.asarray(value).tolist()
               for key, value in solver.getConvergenceHistory().items()}
    reported = [float(value) for value in solver.getResNorms()]
    fatal = bool(problem.fatalFail)
    terminal = np.asarray(solver.getStates()).copy()
    finite = comm.allreduce(bool(np.isfinite(terminal).all()), op=MPI.LAND)
    reset = comm.allreduce(bool(np.array_equal(terminal, freestream)), op=MPI.LAND)
    recovered = mapping.extract(solver)
    solver.setOption("nCycles", 0)
    solver.setOption("nCyclesCoarse", 0)
    solver(problem, writeSolution=False)
    verified = [float(value) for value in solver.getResNorms()]
    unchanged = comm.allreduce(
        bool(np.allclose(terminal, solver.getStates(), rtol=1e-12, atol=1e-12)), op=MPI.LAND,
    )
    ratio = verified[1] / verified[0]
    passed = bool(finite and unchanged and not reset and not fatal and np.isfinite(ratio) and ratio <= target)
    if comm.rank == 0:
        summary = {
            "sample": case["prediction_sample"], "ranks": comm.size,
            "solver_seconds": seconds, "cells": layout.cell_count, "residual_target": target,
            "verified_relative_residual": ratio, "reported_residuals": reported,
            "verified_residuals": verified, "verification_state_unchanged": unchanged,
            "finite_state": finite, "reset_to_freestream": reset, "fatal_fail": fatal,
            "converged": passed,
        }
        for name, value in (("solve.json", summary), ("convergence.json", history)):
            (args.output / name).write_text(json.dumps(value, indent=2) + "\n")
        np.savez(args.output / "corrected.npz", state=recovered)
        print(json.dumps(summary), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

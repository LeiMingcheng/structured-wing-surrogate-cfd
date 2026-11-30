"""Map multi-block structured fields to and from distributed ADFLOW states."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
from scipy.spatial import cKDTree

from surrogate3d.data.schema import STATE_FIELDS


CGNS_DATA = " data"


def _node_data(node: Any) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        return np.asarray(node)
    return np.asarray(node[CGNS_DATA])


def _node_coordinates(zone: h5py.Group) -> np.ndarray:
    coordinates = zone["GridCoordinates"]
    raw = np.stack(
        [
            _node_data(coordinates["CoordinateX"]),
            _node_data(coordinates["CoordinateY"]),
            _node_data(coordinates["CoordinateZ"]),
        ],
        axis=-1,
    )
    return np.ascontiguousarray(np.transpose(raw, (2, 1, 0, 3)))


def _cell_centers(nodes: np.ndarray) -> np.ndarray:
    shape = tuple(int(size - 1) for size in nodes.shape[:-1])
    centers = np.zeros(shape + (3,), dtype=np.float64)
    for corner in product((0, 1), repeat=3):
        slices = tuple(slice(offset, offset + extent) for offset, extent in zip(corner, shape))
        centers += nodes[slices + (slice(None),)]
    return centers / 8.0


def _volume_zones(handle: h5py.File) -> list[tuple[str, h5py.Group]]:
    zones: list[tuple[str, h5py.Group]] = []
    for base in handle.values():
        if not hasattr(base, "items"):
            continue
        for name, zone in base.items():
            if hasattr(zone, "keys") and "GridCoordinates" in zone:
                zones.append((str(name), zone))
    return zones


@dataclass(frozen=True)
class StructuredStateLayout:
    """Global block-major cell layout shared by prediction and solver states."""

    block_names: tuple[str, ...]
    block_shapes: tuple[tuple[int, int, int], ...]
    coords: np.ndarray
    block_id: np.ndarray
    ijk: np.ndarray

    @classmethod
    def from_cgns(cls, path: str | Path) -> "StructuredStateLayout":
        path = Path(path).expanduser().resolve()
        names: list[str] = []
        shapes: list[tuple[int, int, int]] = []
        coords: list[np.ndarray] = []
        block_ids: list[np.ndarray] = []
        indices: list[np.ndarray] = []
        with h5py.File(path, "r") as handle:
            for block_index, (name, zone) in enumerate(_volume_zones(handle)):
                centers = _cell_centers(_node_coordinates(zone))
                shape = tuple(int(value) for value in centers.shape[:3])
                grid = np.meshgrid(
                    *(np.arange(size, dtype=np.int32) for size in shape),
                    indexing="ij",
                )
                names.append(name)
                shapes.append(shape)
                coords.append(centers.reshape(-1, 3))
                block_ids.append(np.full(int(np.prod(shape)), block_index, dtype=np.int32))
                indices.append(np.stack(grid, axis=-1).reshape(-1, 3))
        return cls(
            block_names=tuple(names),
            block_shapes=tuple(shapes),
            coords=np.concatenate(coords, axis=0),
            block_id=np.concatenate(block_ids, axis=0),
            ijk=np.concatenate(indices, axis=0),
        )

    @property
    def cell_count(self) -> int:
        return int(self.coords.shape[0])

    @property
    def target_shapes(self) -> dict[str, tuple[int, int, int]]:
        return dict(zip(self.block_names, self.block_shapes))

    def flatten_blocks(
        self,
        blocks: Mapping[int, Any],
        block_names: Mapping[int, str],
    ) -> np.ndarray:
        by_name = {str(block_names[int(index)]): value for index, value in blocks.items()}
        flattened: list[np.ndarray] = []
        for name, shape in zip(self.block_names, self.block_shapes):
            values = by_name[name]
            if hasattr(values, "detach"):
                values = values.detach().cpu().numpy()
            array = np.asarray(values)
            if array.ndim == 5:
                array = array[0]
            if array.shape != (len(STATE_FIELDS), *shape):
                raise ValueError(
                    f"Block {name} has state shape {array.shape}, expected "
                    f"{(len(STATE_FIELDS), *shape)}"
                )
            flattened.append(np.moveaxis(array, 0, -1).reshape(-1, len(STATE_FIELDS)))
        return np.concatenate(flattened, axis=0)

    def split_state(self, state: np.ndarray) -> dict[str, np.ndarray]:
        state = np.asarray(state)
        if state.shape != (self.cell_count, len(STATE_FIELDS)):
            raise ValueError(
                f"state has shape {state.shape}, expected {(self.cell_count, len(STATE_FIELDS))}"
            )
        result: dict[str, np.ndarray] = {}
        start = 0
        for name, shape in zip(self.block_names, self.block_shapes):
            stop = start + int(np.prod(shape))
            result[name] = np.moveaxis(state[start:stop].reshape(*shape, len(STATE_FIELDS)), -1, 0)
            start = stop
        return result


def _comm_rank(comm: Any) -> int:
    return int(comm.Get_rank())


def _comm_size(comm: Any) -> int:
    return int(comm.Get_size())


class DistributedADflowStateMap:
    """One-time coordinate map for a resident solver and fixed structured mesh."""

    def __init__(
        self,
        solver: Any,
        layout: StructuredStateLayout,
        comm: Any,
        *,
        coordinate_tolerance: float = 1.0e-8,
    ) -> None:
        self.layout = layout
        self.comm = comm
        self.n_vars = int(solver.adflow.flowvarrefstate.nw)
        local_state_size = int(np.asarray(solver.getStates()).size)
        self.local_cell_count = local_state_size // self.n_vars
        local_centers = np.asarray(
            solver.adflow.utils.getcellcenters(1, self.local_cell_count),
            dtype=np.float64,
        ).T
        local_zone_ids = np.asarray(
            solver.adflow.utils.getcellcgnsblockids(1, self.local_cell_count),
            dtype=np.int64,
        ).reshape(-1)
        zone_ids = {str(name): int(value) for name, value in solver.CGNSZoneNameIDs.items()}

        local_global = np.full(self.local_cell_count, -1, dtype=np.int64)
        offsets = np.cumsum((0, *(int(np.prod(shape)) for shape in layout.block_shapes)))
        max_distance = 0.0
        for block_index, name in enumerate(layout.block_names):
            selected = np.where(local_zone_ids == zone_ids[name])[0]
            if selected.size == 0:
                continue
            start, stop = int(offsets[block_index]), int(offsets[block_index + 1])
            distance, local_index = cKDTree(layout.coords[start:stop]).query(
                local_centers[selected],
                k=1,
                workers=1,
            )
            max_distance = max(max_distance, float(np.max(distance)))
            local_global[selected] = start + np.asarray(local_index, dtype=np.int64)
        if np.any(local_global < 0):
            raise ValueError(
                "ADFLOW returned cells whose CGNS block IDs are absent from the layout"
            )
        if max_distance > float(coordinate_tolerance):
            raise ValueError(
                f"ADFLOW-to-structured cell mapping distance {max_distance:.6e} exceeds "
                f"{float(coordinate_tolerance):.6e}"
            )
        gathered = comm.allgather(local_global)
        coverage = np.bincount(np.concatenate(gathered), minlength=layout.cell_count)
        if coverage.shape[0] != layout.cell_count or not np.all(coverage == 1):
            raise ValueError(
                "ADFLOW distributed cell mapping does not cover each structured cell once"
            )
        self.local_global_indices = local_global
        self.metadata = {
            "mpi_ranks": _comm_size(comm),
            "rank": _comm_rank(comm),
            "local_cells": self.local_cell_count,
            "global_cells": layout.cell_count,
            "state_variables": self.n_vars,
            "maximum_coordinate_distance": max_distance,
        }

    def inject(self, solver: Any, aero_problem: Any, primitive_state: np.ndarray) -> None:
        primitive_state = np.asarray(primitive_state, dtype=np.float64)
        local = primitive_state[self.local_global_indices]
        rho = local[:, 0]
        velocity = local[:, 1:4]
        pressure = local[:, 4]
        rho_energy = pressure / 0.4 + 0.5 * rho * np.sum(velocity * velocity, axis=1)

        states = np.asarray(solver.getStates(), dtype=np.float64).copy()
        states[0 :: self.n_vars] = rho
        states[1 :: self.n_vars] = velocity[:, 0]
        states[2 :: self.n_vars] = velocity[:, 1]
        states[3 :: self.n_vars] = velocity[:, 2]
        states[4 :: self.n_vars] = rho_energy
        states[5 :: self.n_vars] = local[:, 5]
        solver.setStates(states)
        aero_problem.adflowData.stateInfo = solver._getInfo()
        aero_problem.adflowData.oldWinf = solver.adflow.flowvarrefstate.winf[0:5].copy()
        aero_problem.adflowData.ank_cfl = solver.getOption("ANKCFL0")
        self.comm.Barrier()

    def extract(self, solver: Any) -> np.ndarray | None:
        states = np.asarray(solver.getStates(), dtype=np.float64)
        local = np.empty((self.local_cell_count, len(STATE_FIELDS)), dtype=np.float64)
        rho = states[0 :: self.n_vars]
        velocity = np.stack(
            (
                states[1 :: self.n_vars],
                states[2 :: self.n_vars],
                states[3 :: self.n_vars],
            ),
            axis=1,
        )
        rho_energy = states[4 :: self.n_vars]
        local[:, 0] = rho
        local[:, 1:4] = velocity
        local[:, 4] = 0.4 * (rho_energy - 0.5 * rho * np.sum(velocity * velocity, axis=1))
        local[:, 5] = states[5 :: self.n_vars]
        gathered = self.comm.gather((self.local_global_indices, local), root=0)
        if _comm_rank(self.comm) != 0:
            return None
        global_state = np.empty((self.layout.cell_count, len(STATE_FIELDS)), dtype=np.float64)
        for indices, values in gathered:
            global_state[np.asarray(indices, dtype=np.int64)] = values
        return global_state


def write_model_state_npz(
    path: str | Path,
    layout: StructuredStateLayout,
    state: np.ndarray,
    *,
    metadata: Mapping[str, Any] | None = None,
    include_layout: bool = True,
) -> Path:
    """Write a compact model-facing state without CGNS derived fields."""

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    arrays: dict[str, np.ndarray] = {
        "state": np.asarray(state, dtype=np.float32),
        "block_cell_shape": np.asarray(layout.block_shapes, dtype=np.int32),
        "block_names": np.asarray(layout.block_names, dtype=str),
        "state_fields": np.asarray(STATE_FIELDS, dtype=str),
        "metadata_json": np.asarray(json.dumps(dict(metadata or {}), sort_keys=True)),
    }
    if include_layout:
        arrays.update(
            {
                "coords": np.asarray(layout.coords, dtype=np.float32),
                "block_id": layout.block_id,
                "ijk": layout.ijk,
            }
        )
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    return path


def write_model_layout_npz(path: str | Path, layout: StructuredStateLayout) -> Path:
    """Write geometry and block indexing once for all states on one fixed mesh."""

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(
            stream,
            coords=np.asarray(layout.coords, dtype=np.float32),
            block_id=layout.block_id,
            ijk=layout.ijk,
            block_cell_shape=np.asarray(layout.block_shapes, dtype=np.int32),
            block_names=np.asarray(layout.block_names, dtype=str),
        )
    return path


__all__ = [
    "DistributedADflowStateMap",
    "StructuredStateLayout",
    "write_model_layout_npz",
    "write_model_state_npz",
]

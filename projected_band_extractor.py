#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export band energies and projected weights from VASP vasprun.xml.

This script extracts the same projection selections used by
`sumo-bandplot -f vasprun.xml --project ...` and writes tabular data that can
be plotted elsewhere.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.plotter import BSPlotter
from pymatgen.io.vasp import Vasprun

ALL_ORBITALS = ("s", "p", "d", "f")
SPIN_LABELS = {Spin.up: "up", Spin.down: "down"}


def parse_projection_selection(project_text: str) -> list[str | tuple[str, tuple[str, ...]]]:
    """Parse a sumo-style projection string such as ``C.p,O.p,Ti.d``."""
    selections: list[str | tuple[str, tuple[str, ...]]] = []
    if not project_text.strip():
        raise ValueError("Projection string is empty.")

    for raw_item in project_text.split(","):
        item = raw_item.strip()
        if not item:
            continue

        parts = [part.strip() for part in item.split(".") if part.strip()]
        if not parts:
            continue

        element = parts[0]
        if len(parts) == 1:
            selections.append(element)
            continue

        orbitals = tuple(parts[1:])
        invalid = [orb for orb in orbitals if orb not in ALL_ORBITALS]
        if invalid:
            valid = ", ".join(ALL_ORBITALS)
            invalid_text = ", ".join(invalid)
            raise ValueError(
                f"Unsupported orbital(s): {invalid_text}. Valid orbitals: {valid}."
            )
        selections.append((element, orbitals))

    if not selections:
        raise ValueError("No valid projection selections were parsed.")
    return selections


def selection_label(selection: str | tuple[str, tuple[str, ...]]) -> str:
    if isinstance(selection, str):
        return selection
    element, orbitals = selection
    return f"{element}.{'+'.join(orbitals)}"


def get_sumo_like_projections(bandstructure, selection, normalise: str = "all"):
    """Reproduce sumo's element/orbital projection aggregation logic."""
    spins = list(bandstructure.bands.keys())
    nbands = bandstructure.nb_bands
    nkpts = len(bandstructure.kpoints)
    elements = tuple(bandstructure.structure.symbol_set)

    selector = {element: list(ALL_ORBITALS) for element in elements}
    raw = bandstructure.get_projections_on_elements_and_orbitals(selector)

    dict_proj = defaultdict(lambda: defaultdict(dict))
    sum_proj = {spin: np.zeros((nbands, nkpts)) for spin in spins}

    for spin in spins:
        for element in elements:
            for orbital in ALL_ORBITALS:
                values = np.array(
                    [
                        [raw[spin][band][kpoint][element][orbital] for kpoint in range(nkpts)]
                        for band in range(nbands)
                    ]
                )
                dict_proj[element][orbital][spin] = values
                if normalise == "all":
                    sum_proj[spin] += values

    projected = []
    for spec in selection:
        if isinstance(spec, str):
            element = spec
            orbitals = ALL_ORBITALS
        else:
            element, orbitals = spec

        if element not in dict_proj:
            available = ", ".join(elements)
            raise ValueError(f"Element '{element}' not found. Available elements: {available}")

        proj = {spin: np.zeros((nbands, nkpts)) for spin in spins}
        for spin in spins:
            for orbital in orbitals:
                proj[spin] += dict_proj[element][orbital][spin]
                if normalise == "select":
                    sum_proj[spin] += dict_proj[element][orbital][spin]
        projected.append(proj)

    if normalise:
        with np.errstate(divide="ignore", invalid="ignore"):
            for proj in projected:
                for spin in spins:
                    proj[spin] = np.nan_to_num(proj[spin] / sum_proj[spin])

    return projected


def flatten_branch_data(branches: Iterable[Iterable[float]]) -> list[float]:
    flat: list[float] = []
    for index, branch in enumerate(branches):
        values = list(branch)
        flat.extend(values if index == 0 else values[1:])
    return flat


def flatten_band_data(branches: Iterable[Iterable[Iterable[float]]]) -> np.ndarray:
    merged_bands: list[list[float]] = []
    for branch_index, branch in enumerate(branches):
        if branch_index == 0:
            merged_bands = [list(band) for band in branch]
        else:
            for band_index, band in enumerate(branch):
                merged_bands[band_index].extend(list(band[1:]))
    return np.array(merged_bands).T


def export_energy_csv(x_flat, bands_array, output_file: Path):
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["k_path"] + [f"Band_{i + 1}" for i in range(bands_array.shape[1])]
        writer.writerow(header)
        for row_index, x_value in enumerate(x_flat):
            row = [f"{x_value:.6f}"] + [f"{bands_array[row_index, j]:.6f}" for j in range(bands_array.shape[1])]
            writer.writerow(row)


def export_projection_csv(x_flat, bands_array, projections, selections, output_file: Path):
    spins = list(projections[0].keys()) if projections else []
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["k_path", "band_index", "energy", "spin", "projection", "weight"])
        for spin in spins:
            spin_name = SPIN_LABELS.get(spin, str(spin))
            for band_index in range(bands_array.shape[1]):
                for k_index, x_value in enumerate(x_flat):
                    energy = bands_array[k_index, band_index]
                    for label, proj in zip(selections, projections):
                        weight = proj[spin][band_index, k_index]
                        writer.writerow(
                            [
                                f"{x_value:.6f}",
                                band_index + 1,
                                f"{energy:.6f}",
                                spin_name,
                                selection_label(label),
                                f"{weight:.8f}",
                            ]
                        )


def export_ticks_csv(ticks, output_file: Path):
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x_position", "label"])
        for pos, label in zip(ticks["distance"], ticks["label"]):
            writer.writerow([f"{pos:.6f}", label])


def main():
    parser = argparse.ArgumentParser(
        description="提取与 sumo-bandplot --project 一致的投影能带数据。"
    )
    parser.add_argument("-f", "--filename", default="vasprun.xml", help="vasprun.xml 文件路径")
    parser.add_argument(
        "--project",
        required=True,
        help="sumo 风格投影选择，例如: C.p,O.p,Ti.d",
    )
    parser.add_argument(
        "--normalise",
        choices=("all", "select", "none"),
        default="all",
        help="与 sumo 相同的投影归一化方式，默认 all",
    )
    parser.add_argument("--energy-output", default="band_data.csv", help="能带能量 CSV 输出文件")
    parser.add_argument(
        "--projection-output",
        default="projected_band_data.csv",
        help="投影权重 CSV 输出文件",
    )
    parser.add_argument("--tick-output", default="kpath_ticks.csv", help="高对称点 CSV 输出文件")
    args = parser.parse_args()

    normalise = None if args.normalise == "none" else args.normalise
    selections = parse_projection_selection(args.project)

    vasprun = Vasprun(args.filename, parse_projected_eigen=True)
    bandstructure = vasprun.get_band_structure(line_mode=True)

    plotter = BSPlotter(bandstructure)
    plot_data = plotter.bs_plot_data()

    x_flat = flatten_branch_data(plot_data["distances"])
    spin = list(plot_data["energy"].keys())[0]
    bands_array = flatten_band_data(plot_data["energy"][spin])

    if len(x_flat) != bands_array.shape[0]:
        raise ValueError(
            f"Mismatch: k-points = {len(x_flat)}, bands_array = {bands_array.shape[0]}"
        )

    projections = get_sumo_like_projections(bandstructure, selections, normalise=normalise)
    for proj in projections:
        for proj_spin in proj:
            if proj[proj_spin].shape[::-1] == bands_array.shape:
                continue
            if proj[proj_spin].T.shape == bands_array.shape:
                proj[proj_spin] = proj[proj_spin]
            else:
                raise ValueError(
                    "Projection array shape does not match band energy array: "
                    f"{proj[proj_spin].shape} vs {bands_array.T.shape}"
                )

    export_energy_csv(x_flat, bands_array, Path(args.energy_output))
    export_projection_csv(
        x_flat,
        bands_array,
        projections,
        selections,
        Path(args.projection_output),
    )
    export_ticks_csv(plot_data["ticks"], Path(args.tick_output))

    print(f"Band energies exported to: {args.energy_output}")
    print(f"Projected weights exported to: {args.projection_output}")
    print(f"K-path ticks exported to: {args.tick_output}")
    print("Selections:", ", ".join(selection_label(item) for item in selections))


if __name__ == "__main__":
    main()

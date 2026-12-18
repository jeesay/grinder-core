#!/usr/bin/env python3
"""Extract RELION Class3D plotting datasets from a job directory into JSON."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Annotated, Any

import pandas as pd
import typer

import star_gate as sg

app = typer.Typer(
    add_completion=False,
    help="Export RELION Class3D diagnostic and plotting tables to JSON.",
)

ITER_MODEL_RE = re.compile(r"^run_it(\d+)_model\.star$")

SHELL_METRICS = (
    "rlnGoldStandardFsc",
    "rlnSsnrMap",
    "fsc_proxy_from_ssnr",
    "rlnFourierCompleteness",
    "rlnReferenceSigma2",
    "rlnReferenceTau2",
    "rlnSpectralOrientabilityContribution",
)

def read_star_blocks(file_path: str) -> dict[sg.Block]:
    print('Load... ',file_path)
    cargo = sg.StarGate()
    cargo.read(file_path)
    print('Done!',cargo.db.keys())
    return cargo.db

def discover_iterations(job_dir: Path) -> list[int]:
    iters: set[int] = set()
    for path in job_dir.iterdir():
        match = ITER_MODEL_RE.match(path.name)
        if match:
            iters.add(int(match.group(1)))
    return sorted(iters)


def _records_to_json_safe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert NaN/NA values from DataFrame exports to None for clean JSON."""
    return [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in records
    ]


def build_shell_matrices_df(
    models_by_iter: dict[int, Any],
    iterations: list[int],
    sorted_class_blocks: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Assemble per-class, per-metric shell-by-iteration matrices using pandas."""
    iter_labels = [f"it{it:03d}" for it in iterations]
    shell_matrices: dict[str, dict[str, dict[str, Any]]] = {}

    for cls_block in sorted_class_blocks:
        cls_key = cls_block.replace("model_", "")
        frames: list[pd.DataFrame] = []

        for it in iterations:
            blocks : dict[sg.Block] = models_by_iter[it]
            # In StarGate, get the table as a pandas DataFrame
            table = blocks[cls_block].table().df.copy()
            if table.empty:
                continue

            table["rlnSpectralIndex"] = pd.to_numeric(
                table["rlnSpectralIndex"], errors="coerce"
            )
            table["iteration_label"] = f"it{it:03d}"

            if (
                "rlnSsnrMap" in table.columns
                and "fsc_proxy_from_ssnr" not in table.columns
            ):
                ssnr = pd.to_numeric(table["rlnSsnrMap"], errors="coerce")
                denom = ssnr + 1.0
                table["fsc_proxy_from_ssnr"] = ssnr.where(denom != 0.0) / denom.where(
                    denom != 0.0
                )

            frames.append(table)

        if not frames:
            shell_matrices[cls_key] = {}
            continue

        combined = pd.concat(frames, ignore_index=True).dropna(
            subset=["rlnSpectralIndex"]
        )
        combined["rlnSpectralIndex"] = combined["rlnSpectralIndex"].astype(int)

        meta_cols = [
            c
            for c in ("rlnResolution", "rlnAngstromResolution")
            if c in combined.columns
        ]
        if meta_cols:
            meta_df = (
                combined.sort_values("iteration_label")
                .groupby("rlnSpectralIndex", as_index=True)[meta_cols]
                .first()
            )
        else:
            meta_df = pd.DataFrame(
                index=pd.Index(
                    sorted(combined["rlnSpectralIndex"].unique()),
                    name="rlnSpectralIndex",
                )
            )

        metric_tables: dict[str, dict[str, Any]] = {}
        for metric in SHELL_METRICS:
            if metric not in combined.columns:
                continue

            piv = combined.pivot(
                index="rlnSpectralIndex",
                columns="iteration_label",
                values=metric,
            ).reindex(columns=iter_labels)

            merged = meta_df.join(piv, how="outer").sort_index().reset_index()
            metric_tables[metric] = {
                "index_column": "rlnSpectralIndex",
                "iteration_columns": iter_labels,
                "rows": _records_to_json_safe(merged.to_dict(orient="records")),
            }

        shell_matrices[cls_key] = metric_tables

    return shell_matrices


def build_distribution_evolution_df(
    job_dir: Path,
    models_by_iter: dict[int, Any],
    iterations: list[int],
    data_by_iter: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Assemble class distribution and particle count tables across iterations using pandas."""
    long_frames: list[pd.DataFrame] = []

    for it in iterations:
        print('Iteration:',it)
        model_blocks = models_by_iter[it]
        cls_df = model_blocks["model_classes"].table().df.copy()
        if cls_df.empty:
            continue

        if "rlnClassNumber" in cls_df.columns:
            cls_df["class_number"] = pd.to_numeric(
                cls_df["rlnClassNumber"], errors="coerce"
            ).astype(int)
        else:
            cls_df["class_number"] = range(1, len(cls_df) + 1)

        cls_df["class"] = cls_df["class_number"].map(lambda n: f"class_{n}")
        cls_df["iteration"] = it
        cls_df["iteration_label"] = f"it{it:03d}"

        if "rlnClassDistribution" in cls_df.columns:
            cls_df["rlnClassDistribution"] = pd.to_numeric(
                cls_df["rlnClassDistribution"], errors="coerce"
            )

        print(cls_df)
        # Read `run_it<it>_data.star` to get exact ptcls distribution
        data_path = job_dir / f"run_it{it:03d}_data.star"
        has_data_star = data_path.exists()
        exact_map: dict[int, int] = {}
        n_total: int | float | None = None

        if has_data_star:
            if data_by_iter is not None and it in data_by_iter:
                data_blocks = data_by_iter[it]
            else:
                data_blocks = read_star_blocks(data_path)
            part_df = data_blocks["particles"].table().df
            n_total = len(part_df)
            if not part_df.empty and "rlnClassNumber" in part_df.columns:
                vc = (
                    pd.to_numeric(part_df["rlnClassNumber"], errors="coerce")
                    .dropna()
                    .astype(int)
                    .value_counts()
                )
                exact_map = vc.to_dict()

        if n_total is None:
            gen_df = model_blocks.datablock("model_general").table().df
            if not gen_df.empty:
                for candidate_key in ("rlnNrParticles", "rlnParticleNumber"):
                    if candidate_key in gen_df.columns:
                        val = pd.to_numeric(
                            gen_df[candidate_key].iloc[0], errors="coerce"
                        )
                        if pd.notna(val):
                            n_total = (
                                int(val) if float(val).is_integer() else float(val)
                            )
                            break

        cls_df["n_total_reference"] = n_total
        if "rlnClassDistribution" in cls_df.columns and n_total is not None:
            cls_df["expected_particles"] = cls_df["rlnClassDistribution"] * float(
                n_total
            )
        else:
            cls_df["expected_particles"] = None

        cls_df["exact_particles"] = (
            cls_df["class_number"].map(exact_map) if has_data_star else None
        )

        keep_cols = [
            "iteration",
            "iteration_label",
            "class_number",
            "class",
            "rlnClassDistribution",
            "expected_particles",
            "exact_particles",
            "n_total_reference",
        ]
        for extra_col in (
            "rlnEstimatedResolution",
            "rlnAccuracyRotations",
            "rlnAccuracyTranslationsAngstrom",
        ):
            if extra_col in cls_df.columns:
                keep_cols.append(extra_col)

        long_frames.append(cls_df[keep_cols])

    if not long_frames:
        return {
            "by_class": {},
            "stacked_distribution": [],
            "stacked_expected_particles": [],
            "stacked_exact_particles": [],
        }

    long_df = pd.concat(long_frames, ignore_index=True).sort_values(
        ["iteration", "class_number"]
    )

    by_class_series: dict[str, list[dict[str, Any]]] = {}
    for cls_name, grp in long_df.groupby("class", sort=False):
        by_class_series[str(cls_name)] = _records_to_json_safe(
            grp.to_dict(orient="records")
        )

    class_cols = sorted(
        long_df["class"].unique(),
        key=lambda label: int(label.rsplit("_", 1)[1]),
    )

    def _pivot_metric(col_name: str) -> list[dict[str, Any]]:
        if col_name not in long_df.columns:
            return []
        piv = (
            long_df.pivot(index="iteration", columns="class", values=col_name)
            .reindex(index=iterations, columns=class_cols)
            .reset_index()
        )
        piv.insert(
            1,
            "iteration_label",
            piv["iteration"].map(lambda i: f"it{int(i):03d}"),
        )
        return _records_to_json_safe(piv.to_dict(orient="records"))

    return {
        "by_class": by_class_series,
        "stacked_distribution": _pivot_metric("rlnClassDistribution"),
        "stacked_expected_particles": _pivot_metric("expected_particles"),
        "stacked_exact_particles": _pivot_metric("exact_particles"),
    }


def _extract_optimiser_values(opt_blocks: Any) -> dict[str, float | None]:
    """Read orientation and class change scalars from data_optimiser_general."""
    keys = ("rlnChangesOptimalOrientations", "rlnChangesOptimalClasses")
    out: dict[str, float | None] = {k: None for k in keys}

    try:
        df = opt_blocks.datablock("optimiser_general").table().df
    except Exception:
        return out

    if df is None or df.empty:
        return out

    for k in keys:
        if k in df.columns:
            val = pd.to_numeric(df[k].iloc[0], errors="coerce")
            out[k] = None if pd.isna(val) else float(val)

    if len(df.columns) >= 2 and any(v is None for v in out.values()):
        key_col, val_col = df.columns[0], df.columns[1]
        for _, row in df.iterrows():
            tag = str(row[key_col]).lstrip("_")
            if tag in out and out[tag] is None:
                val = pd.to_numeric(row[val_col], errors="coerce")
                if pd.notna(val):
                    out[tag] = float(val)

    return out


def build_optimiser_convergence_df(
    job_dir: Path,
    iterations: list[int],
    read_star_fn: Any = read_star_blocks,
) -> list[dict[str, Any]]:
    """Build iteration-ordered convergence records from run_it???_optimiser.star."""
    rows: list[dict[str, Any]] = []

    for it in iterations:
        opt_path = job_dir / f"run_it{it:03d}_optimiser.star"
        if not opt_path.exists():
            continue

        opt_blocks = read_star_fn(opt_path)
        vals = _extract_optimiser_values(opt_blocks)
        rows.append({
            "iteration": it,
            "iteration_label": f"it{it:03d}",
            "rlnChangesOptimalOrientations": vals[
                "rlnChangesOptimalOrientations"
            ],
            "rlnChangesOptimalClasses": vals["rlnChangesOptimalClasses"],
        })

    if not rows:
        return []

    conv_df = pd.DataFrame(rows).sort_values("iteration").reset_index(drop=True)
    return _records_to_json_safe(conv_df.to_dict(orient="records"))


def _discover_class_blocks(models_by_iter: dict[int, Any]) -> list[str]:
    class_blocks: set[str] = set()
    for db in models_by_iter.values():
        for name in [b.id for b in db.values()]:
            if re.fullmatch(r"model_class_\d+", name):
                class_blocks.add(name)
    return sorted(class_blocks, key=lambda name: int(name.rsplit("_", 1)[1]))


def build_payload(job_dir: Path) -> dict[str, Any]:
    iterations = discover_iterations(job_dir)
    iter_labels = [f"it{it:03d}" for it in iterations]
    # Read STAR files
    models_by_iter = {}
    for it in iterations:
        print('Iteration',it)
        cargo = sg.StarGate()
        cargo.read(job_dir / f"run_it{it:03d}_model.star")
        print(cargo.db.keys())
        models_by_iter[it] = cargo.db

    sorted_class_blocks = _discover_class_blocks(models_by_iter)
    print('sorted_class_blocks... Done!')
    shells = build_shell_matrices_df(models_by_iter, iterations, sorted_class_blocks)
    print('shells... Done!')
    distrib = build_distribution_evolution_df(job_dir, models_by_iter, iterations)
    print('Distribution... Done!')
    convergence = build_optimiser_convergence_df(job_dir, iterations, read_star_blocks)
    return {
        "job_directory": str(job_dir),
        "iterations": iterations,
        "iteration_labels": iter_labels,
        "classes": [c.replace("model_", "") for c in sorted_class_blocks],
        "shell_matrices": shells,
        "class_distribution_evolution": distrib,
        "optimiser_convergence": convergence,
    }


@app.command()
def run(
    job_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            resolve_path=False,
            help="Path to the RELION Class3D job directory (e.g., Class3D/job012).",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output",
            help="Output JSON file path.",
        ),
    ] = Path("class3d_plot_data.json"),
    indent: Annotated[
        int,
        typer.Option(
            "--indent",
            min=0,
            max=4,
            help="JSON indentation level.",
        ),
    ] = 2,
) -> None:
    """Extract shell matrices, class distributions, and optimiser convergence data to JSON."""
    payload = build_payload(job_dir)
    # Save File
    with open(Path(job_dir) / output, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=indent)
    typer.echo(
        f"Wrote {output} ({len(payload['iterations'])} iterations, {len(payload['classes'])} classes)"
    )

def main() -> None:
    app()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Reproduce CryoSPARC 'Curate Exposures' plots from RELION MotionCorr & CtfFind STAR files
using `star_gate`, and export accepted_micrographs.star / rejected_micrographs.star
preserving data_optics.

Compute CryoSPARC-style & literature exposure QC metrics from RELION MotionCorr &
CtfFind STAR files using `star_gate`, export accepted/rejected STAR files preserving
data_optics, compute Spearman correlations, and save the curated DataFrame as JSON.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from typing import Optional

import star_gate as sg


app = typer.Typer(help="Curate RELION exposures with CryoSPARC-style plots and export STAR files.")


# ---------------------------------------------------------------------------
# 1. star_gate reader & optics-preserving writer
# ---------------------------------------------------------------------------
def read_starfile(star_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Parse a RELION STAR file via star_gate into (optics_df, micrographs_df, mic_block_name)."""
    cargo = sg.StarGate()
    cargo.read(str(star_path))

    optics_df = cargo.datablock("optics").table().df if cargo.datablock("optics") is not None else None

    if optics_df is None:
        optics_df = pd.DataFrame()

    for candidate in ("micrographs", "movies"):
        mic_df = cargo.datablock(candidate).table().df if cargo.datablock(candidate) is not None else None
        if mic_df is not None and not mic_df.empty:
            return optics_df, mic_df, candidate

    return optics_df, pd.DataFrame(), "micrographs"

def extract_optics_block(star_path: Path) -> Optional[str]:
    """Return the verbatim data_optics block from a RELION STAR file, or None if not found."""
    pass


def _get_table_df(cargo: object, block_name: str) -> Optional[pd.DataFrame]:
    """Extract a DataFrame via `cargo.datablock(<blockname>).table().df`."""
    datablock_fn = cargo.datablock(block_name) if cargo.datablock(block_name) is not None else None
    if datablock_fn is None:
        return None
    table_fn = datablock_fn.table().df if datablock_fn.table() is not None else None
    return table_fn if table_fn is not None and not table_fn.empty else None



app = typer.Typer(help="Compute RELION exposure QC metrics and export JSON + STAR files.")

SPEARMAN_METRICS: list[str] = [
    "ctf_fit_auc",
    "ctf_water_ring_fit",
    "motion_burst_ratio",
    "ctf_fit_res_A",
]


# ---------------------------------------------------------------------------
# 2. CTFFIND4 *_avrot.txt parser
# ---------------------------------------------------------------------------
def _candidate_avrot_paths(
    mic_name: str,
    ctf_image: Optional[str],
    relion_root: Path,
    ctf_root: Path,
) -> Iterable[Path]:
    seen: set[Path] = set()
    candidates: list[Path] = []
    if ctf_image:
        clean_ctf = ctf_image.split(":", 1)[0]
        p_ctf = Path(clean_ctf)
        avrot_name = p_ctf.with_name(f"{p_ctf.stem}_avrot.txt")
        for base in (relion_root, ctf_root, Path(".")):
            candidates.append((base / avrot_name) if not avrot_name.is_absolute() else avrot_name)
    stem = Path(mic_name).stem
    for folder in (ctf_root, ctf_root / "Movies", relion_root):
        candidates.append(folder / f"{stem}_avrot.txt")
    for p in candidates:
        resolved = p.resolve() if p.exists() else p
        if resolved not in seen:
            seen.add(resolved)
            if p.exists() and p.is_file():
                yield p


def parse_ctffind_avrot(avrot_path: Path) -> Optional[Dict[str, float]]:
    numeric_rows: List[np.ndarray] = []
    for raw in avrot_path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        arr = np.fromstring(line, sep=" ", dtype=float)
        if arr.size > 0:
            numeric_rows.append(arr)
    if len(numeric_rows) < 5:
        return None
    freq = numeric_rows[0]
    fit_q = numeric_rows[4]
    n = min(len(freq), len(fit_q))
    if n < 3:
        return None
    freq, fit_q = freq[:n], fit_q[:n]
    valid = np.isfinite(freq) & np.isfinite(fit_q)
    freq, fit_q = freq[valid], fit_q[valid]
    if len(freq) < 3:
        return None
    freq_span = float(freq[-1] - freq[0])
    auc_norm = float(np.trapezoid(np.clip(fit_q, 0.0, 1.0), freq) / freq_span) if freq_span > 0 else np.nan
    frac_above_05 = float(np.mean(fit_q >= 0.5))
    water_idx = int(np.argmin(np.abs(freq - (1.0 / 3.6))))
    return {
        "ctf_fit_auc": auc_norm,
        "ctf_fit_frac_above_05": frac_above_05,
        "ctf_water_ring_fit": float(fit_q[water_idx]),
    }


# ---------------------------------------------------------------------------
# 3. Motion trajectories & curvature/anisotropy/burst metrics
# ---------------------------------------------------------------------------
def _candidate_shift_paths(
    mic_name: str,
    meta_rel: Optional[str],
    relion_root: Path,
    motion_root: Path,
) -> Iterable[Path]:
    seen: set[Path] = set()
    candidates: List[Path] = []
    if meta_rel:
        meta_path = Path(meta_rel)
        for base in (relion_root, motion_root, Path(".")):
            candidates.append((base / meta_path) if not meta_path.is_absolute() else meta_path)
    stem = Path(mic_name).stem
    for suffix in (".star", "_shifts.star", ".log", "-Full.log"):
        for folder in (motion_root, motion_root / "Movies", relion_root):
            candidates.append(folder / f"{stem}{suffix}")
    for p in candidates:
        resolved = p.resolve() if p.exists() else p
        if resolved not in seen:
            seen.add(resolved)
            if p.exists() and p.is_file():
                yield p


def parse_motioncor2_log(log_path: Path) -> Optional[np.ndarray]:
    pairs: List[Tuple[float, float]] = []
    shift_re = re.compile(r"shift\s*[:=]\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
    for raw in log_path.read_text(errors="ignore").splitlines():
        m = shift_re.search(raw)
        if m:
            pairs.append((float(m.group(1)), float(m.group(2))))
    return np.asarray(pairs, dtype=float) if len(pairs) >= 3 else None


def parse_motion_trajectory(shift_path: Path) -> Optional[np.ndarray]:
    if shift_path.suffix.lower() == ".log":
        return parse_motioncor2_log(shift_path)
    try:
        cargo = _load_starg_cargo(shift_path)
        shift_df = _get_block_df(cargo, "global_shift")
    except Exception:
        shift_df = None
    if shift_df is not None and not shift_df.empty:
        x_col = next((c for c in ("rlnMicrographShiftX", "ShiftX", "x") if c in shift_df.columns), None)
        y_col = next((c for c in ("rlnMicrographShiftY", "ShiftY", "y") if c in shift_df.columns), None)
        if x_col and y_col:
            xy = shift_df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
            if len(xy) >= 3:
                return xy
    return None


def compute_trajectory_metrics(xy: np.ndarray, pixel_size_A: float, burst_steps: int = 3) -> Dict[str, float]:
    raw_steps = np.diff(xy, axis=0)
    raw_lengths = np.linalg.norm(raw_steps, axis=1)
    total_len = float(np.sum(raw_lengths))
    burst_len = float(np.sum(raw_lengths[: min(burst_steps, len(raw_lengths))]))
    burst_ratio = (burst_len / total_len) if total_len > 1e-9 else np.nan
    max_step_px = float(np.max(raw_lengths)) if len(raw_lengths) > 0 else np.nan

    centered = xy - np.mean(xy, axis=0, keepdims=True)
    eigvals = np.linalg.eigvalsh(np.cov(centered.T))
    eig_sum = float(np.sum(eigvals))
    pca_aniso = float(np.max(eigvals) / eig_sum) if eig_sum > 1e-12 else np.nan

    valid = raw_lengths > 1e-9
    steps, lengths = raw_steps[valid], raw_lengths[valid]
    if len(steps) < 2:
        return {
            "motion_curve_turn_rad": np.nan,
            "motion_curve_accel_px": np.nan,
            "motion_curve_kappa_A": np.nan,
            "motion_burst_ratio": burst_ratio,
            "motion_max_step_px": max_step_px,
            "motion_pca_anisotropy": pca_aniso,
            "motion_traj_frames": float(len(xy)),
        }

    v1, v2 = steps[:-1], steps[1:]
    l1, l2 = lengths[:-1], lengths[1:]
    cos_theta = np.clip(np.sum(v1 * v2, axis=1) / (l1 * l2), -1.0, 1.0)
    turn_rad = float(np.sum(np.arccos(cos_theta)))
    cross_z = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    kappa_int_px = float(np.sum(cross_z / np.maximum(l1**2, 1e-12)))
    accel_px = float(np.sum(np.linalg.norm(np.diff(steps, axis=0), axis=1)))
    px_A = pixel_size_A if (math.isfinite(pixel_size_A) and pixel_size_A > 0) else np.nan
    kappa_A = (kappa_int_px / px_A) if math.isfinite(px_A) else np.nan

    return {
        "motion_curve_turn_rad": turn_rad,
        "motion_curve_accel_px": accel_px,
        "motion_curve_kappa_A": kappa_A,
        "motion_burst_ratio": burst_ratio,
        "motion_max_step_px": max_step_px,
        "motion_pca_anisotropy": pca_aniso,
        "motion_traj_frames": float(len(xy)),
    }


# ---------------------------------------------------------------------------
# 4. STAR writer, table loader, thresholds, flags & Spearman
# ---------------------------------------------------------------------------
def _format_star_value(val: object) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if val else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.6f}" if math.isfinite(float(val)) else ""
    s = str(val)
    if s == "":
        return '""'
    if any(ch.isspace() for ch in s) or "#" in s:
        return f'"{s.replace(chr(34), chr(92) + chr(34))}"'
    return s


def write_micrographs_star(
    out_path: Path,
    optics_block: Optional[str],
    mic_block_name: str,
    columns: List[str],
    rows_df: pd.DataFrame,
) -> None:
    parts: List[str] = []
    if optics_block:
        parts.extend([optics_block.rstrip(), ""])
    parts.extend([f"data_{mic_block_name}", "", "loop_"])
    for idx, col in enumerate(columns, start=1):
        parts.append(f"_{col} #{idx}")
    if not rows_df.empty:
        for row in rows_df[columns].itertuples(index=False, name=None):
            parts.append(" ".join(_format_star_value(v) for v in row))
    parts.append("")
    out_path.write_text("\n".join(parts))


def load_curated_table(
    motion_star: Path,
    ctf_star: Path,
    relion_root: Path,
    motion_root: Optional[Path] = None,
    ctf_root: Optional[Path] = None,
    ice_star: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[str], str, List[str]]:
    opt_m, mic_m, block_m = read_relion_star(motion_star)
    opt_c, mic_c, block_c = read_relion_star(ctf_star)

    optics_block = extract_optics_block(ctf_star) or extract_optics_block(motion_star)
    mic_block_name = block_c if not mic_c.empty else block_m
    base_mic_cols = list(mic_c.columns) if not mic_c.empty else list(mic_m.columns)

    join_keys = [k for k in ("rlnMicrographName",) if k in mic_m.columns and k in mic_c.columns]
    if join_keys:
        df = pd.merge(mic_m, mic_c, on=join_keys, how="outer", suffixes=("_mot", "_ctf"))
    else:
        df = pd.concat([mic_m.reset_index(drop=True), mic_c.reset_index(drop=True)], axis=1)

    extra_cols: List[str] = []
    if ice_star is not None:
        _, mic_ice, _ = read_relion_star(ice_star)
        if not mic_ice.empty and "rlnMicrographName" in df.columns and "rlnMicrographName" in mic_ice.columns:
            new_ice_cols = [c for c in mic_ice.columns if c != "rlnMicrographName" and c not in df.columns]
            df = pd.merge(df, mic_ice, on="rlnMicrographName", how="left", suffixes=("", "_ice"))
            extra_cols = new_ice_cols

    export_cols: List[str] = []
    for c in base_mic_cols:
        if c in df.columns:
            export_cols.append(c)
        elif f"{c}_ctf" in df.columns:
            df[c] = df[f"{c}_ctf"].combine_first(df.get(f"{c}_mot", pd.Series(index=df.index)))
            export_cols.append(c)
        elif f"{c}_mot" in df.columns:
            df[c] = df[f"{c}_mot"]
            export_cols.append(c)
    for c in extra_cols:
        if c in df.columns and c not in export_cols:
            export_cols.append(c)

    optics = opt_c if not opt_c.empty else opt_m
    if "rlnOpticsGroup" in df.columns and not optics.empty and "rlnMicrographPixelSize" in optics.columns:
        px_map = optics.set_index("rlnOpticsGroup")["rlnMicrographPixelSize"].to_dict()
        df["pixel_size_A"] = pd.to_numeric(df["rlnOpticsGroup"].map(px_map), errors="coerce")
    else:
        df["pixel_size_A"] = np.nan

    def col(name: str) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        for suffix in ("_ctf", "_mot", "_ice"):
            if f"{name}{suffix}" in df.columns:
                return pd.to_numeric(df[f"{name}{suffix}"], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype=float)

    df["index"] = np.arange(len(df))
    df["ctf_fit_res_A"] = col("rlnCtfMaxResolution")
    df["ctf_fom"] = col("rlnCtfFigureOfMerit")

    defocus_u, defocus_v = col("rlnDefocusU"), col("rlnDefocusV")
    df["defocus_mean_A"] = 0.5 * (defocus_u + defocus_v)
    df["defocus_mean_um"] = df["defocus_mean_A"] / 1e4
    df["astigmatism_A"] = (defocus_u - defocus_v).abs()
    df["astigmatism_um"] = df["astigmatism_A"] / 1e4
    df["astigmatism_angle_deg"] = col("rlnDefocusAngle")
    df["phase_shift_deg"] = col("rlnPhaseShift")

    df["motion_total_px"] = col("rlnAccumMotionTotal")
    df["motion_early_px"] = col("rlnAccumMotionEarly")
    df["motion_late_px"] = col("rlnAccumMotionLate")
    df["motion_total_A"] = df["motion_total_px"] * df["pixel_size_A"]

    # Compute ice thickness from available columns
    ice_series = pd.Series(np.nan, index=df.index, dtype=float)
    for cand in ("rlnIceThickness", "rlnCtfIceThickness", "rlnMicrographIceThickness", "rlnCtfScalefactor"):
        s = col(cand)
        if not s.isna().all():
            ice_series = s
            break
    df["ice_thickness"] = ice_series

    # Trajectory metrics (curvature, acceleration, burst ratio, PCA anisotropy)
    shift_base = motion_root if motion_root is not None else motion_star.parent
    ctf_base = ctf_root if ctf_root is not None else ctf_star.parent

    traj_records: List[Dict[str, float]] = []
    avrot_records: List[Dict[str, float]] = []
    traj_parsed = avrot_parsed = 0

    for _, row in df.iterrows():
        mic_name = str(row.get("rlnMicrographName", ""))
        meta_rel = row.get("rlnMicrographMetadata")
        meta_str = str(meta_rel) if pd.notna(meta_rel) else None
        ctf_img = row.get("rlnCtfImage")
        ctf_str = str(ctf_img) if pd.notna(ctf_img) else None
        px_A = float(row["pixel_size_A"]) if pd.notna(row["pixel_size_A"]) else float("nan")

        traj = next(
            (t for p in _candidate_shift_paths(mic_name, meta_str, relion_root, shift_base) if (t := parse_motion_trajectory(p)) is not None),
            None,
        )
        if traj is not None:
            traj_parsed += 1
            traj_records.append(compute_trajectory_metrics(traj, px_A))
        else:
            traj_records.append({k: np.nan for k in ("motion_curve_turn_rad", "motion_curve_accel_px", "motion_curve_kappa_A", "motion_burst_ratio", "motion_max_step_px", "motion_pca_anisotropy", "motion_traj_frames")})

        avrot = next(
            (a for p in _candidate_avrot_paths(mic_name, ctf_str, relion_root, ctf_base) if (a := parse_ctffind_avrot(p)) is not None),
            None,
        )
        if avrot is not None:
            avrot_parsed += 1
            avrot_records.append(avrot)
        else:
            avrot_records.append({k: np.nan for k in ("ctf_fit_auc", "ctf_fit_frac_above_05", "ctf_water_ring_fit")})

    for extra_df in (pd.DataFrame(traj_records, index=df.index), pd.DataFrame(avrot_records, index=df.index)):
        for k in extra_df.columns:
            df[k] = extra_df[k]

    typer.echo(f"Parsed shift trajectories: {traj_parsed}/{len(df)} | CTFFIND4 _avrot.txt: {avrot_parsed}/{len(df)}")
    return df, optics_block, mic_block_name, export_cols


def apply_thresholds(
    df: pd.DataFrame, thresholds: Dict[str, Tuple[Optional[float], Optional[float]]]
) -> pd.Series:
    accepted = pd.Series(True, index=df.index)
    for metric, (low, high) in thresholds.items():
        if metric not in df.columns or df[metric].isna().all():
            continue
        s = df[metric]
        if low is not None:
            accepted &= s >= low
        if high is not None:
            accepted &= s <= high
    return accepted


def compute_ctf_dropout_flag(df: pd.DataFrame, min_res_A: float = 6.0, min_water_fit: float = 0.5) -> pd.Series:
    res = pd.to_numeric(df.get("ctf_fit_res_A"), errors="coerce")
    water = pd.to_numeric(df.get("ctf_water_ring_fit"), errors="coerce")
    return (res >= min_res_A) & (water >= min_water_fit)


def compute_spearman_correlations(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    available = [c for c in SPEARMAN_METRICS if c in df.columns]
    corr = df[available].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    corr = corr.rename(
        index={"ctf_fit_res_A": "rlnCtfMaxResolution"},
        columns={"ctf_fit_res_A": "rlnCtfMaxResolution"},
    )
    corr.to_csv(out_path)
    return corr


@app.command()
def main(
    motion_star: Path = typer.Option(..., exists=True, dir_okay=False),
    ctf_star: Path = typer.Option(..., exists=True, dir_okay=False),
    motion_root: Optional[Path] = typer.Option(None, exists=True, file_okay=False),
    ctf_root: Optional[Path] = typer.Option(None, exists=True, file_okay=False),
    ice_star: Optional[Path] = typer.Option(None, exists=True, dir_okay=False),
    relion_root: Path = typer.Option(Path("."), exists=True, file_okay=False),
    out_dir: Path = typer.Option(Path("curate_exposures_data"), file_okay=False),
    max_ctf_res: float = typer.Option(6.0),
    min_defocus_um: float = typer.Option(0.4),
    max_defocus_um: float = typer.Option(3.5),
    max_astig_um: float = typer.Option(0.8),
    max_motion_px: float = typer.Option(40.0),
    max_motion_curve_rad: Optional[float] = typer.Option(None),
    max_burst_ratio: Optional[float] = typer.Option(None),
    min_ctf_auc: Optional[float] = typer.Option(None),
    min_fom: float = typer.Option(0.05),
    min_ice_thickness: Optional[float] = typer.Option(None),
    max_ice_thickness: Optional[float] = typer.Option(None),
    dropout_min_res_A: float = typer.Option(6.0),
    dropout_min_water_fit: float = typer.Option(0.5),
    reject_ctf_dropouts: bool = typer.Option(False),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds: Dict[str, Tuple[Optional[float], Optional[float]]] = {
        "ctf_fit_res_A": (None, max_ctf_res),
        "defocus_mean_um": (min_defocus_um, max_defocus_um),
        "astigmatism_um": (None, max_astig_um),
        "motion_total_px": (None, max_motion_px),
        "motion_curve_turn_rad": (None, max_motion_curve_rad),
        "motion_burst_ratio": (None, max_burst_ratio),
        "ctf_fit_auc": (min_ctf_auc, None),
        "ctf_fom": (min_fom, None),
        "ice_thickness": (min_ice_thickness, max_ice_thickness),
    }

    df, optics_block, mic_block_name, export_cols = load_curated_table(
        motion_star=motion_star,
        ctf_star=ctf_star,
        relion_root=relion_root,
        motion_root=motion_root,
        ctf_root=ctf_root,
        ice_star=ice_star,
    )
    accepted = apply_thresholds(df, thresholds)
    dropout_flag = compute_ctf_dropout_flag(df, dropout_min_res_A, dropout_min_water_fit)
    df["ctf_res_dropout_flag"] = dropout_flag
    if reject_ctf_dropouts:
        accepted = accepted & ~dropout_flag
    df["accepted"] = accepted

    write_micrographs_star(out_dir / "accepted_micrographs.star", optics_block, mic_block_name, export_cols, df.loc[accepted])
    write_micrographs_star(out_dir / "rejected_micrographs.star", optics_block, mic_block_name, export_cols, df.loc[~accepted])

    spearman_df = compute_spearman_correlations(df, out_dir / "spearman_correlations.csv")
    typer.echo("\nSpearman correlations:")
    typer.echo(spearman_df.round(3).to_string())

    # Save DataFrame as JSON (records preserves column order & NaN -> null cleanly)
    json_path = out_dir / "curated_exposures.json"
    df.to_json(json_path, orient="records", indent=2)

    # Save threshold metadata alongside JSON so the plotter can draw dashed bounds
    meta_path = out_dir / "thresholds.json"
    meta_path.write_text(json.dumps({k: [v[0], v[1]] for k, v in thresholds.items()}, indent=2))

    typer.echo(f"\nSaved {json_path} ({len(df)} rows; accepted={int(accepted.sum())}, dropouts={int(dropout_flag.sum())})")


if __name__ == "__main__":
    app()
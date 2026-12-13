"""
Pure logic module for the Decision Support System (DSS):
Seleksi Penerima Bantuan UKT Departemen Forensik HIMATIF.

Implements Hybrid Filtering (Hard Filter + Emergency Priority Bypass)
and TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)
with dynamic weight normalization and quota allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: list[str] = [
    "nim",
    "nama_mahasiswa",
    "semester",
    "status_beasiswa_lain",
    "status_darurat",
    "penghasilan_ortu",
    "jumlah_tanggungan",
    "skor_aset_rumah",
    "skor_kondisi_khusus",
    "ipk",
    "tautan_bukti_gaji",
    "tautan_foto_rumah",
    "status_validasi_survei",
]

CRITERIA_CONFIG: dict[str, dict[str, Any]] = {
    "penghasilan_ortu": {
        "label": "Penghasilan Orang Tua",
        "type": "Cost",
        "default_weight": 0.35,
        "description": "Semakin rendah penghasilan orang tua, semakin diprioritaskan.",
    },
    "jumlah_tanggungan": {
        "label": "Jumlah Tanggungan",
        "type": "Benefit",
        "default_weight": 0.25,
        "description": "Semakin banyak tanggungan keluarga, semakin diprioritaskan.",
    },
    "skor_aset_rumah": {
        "label": "Skor Aset Rumah",
        "type": "Benefit",
        "default_weight": 0.20,
        "description": "Skor kondisi kerentanan aset/tempat tinggal (lebih tinggi = lebih membutuhkan).",
    },
    "skor_kondisi_khusus": {
        "label": "Skor Kondisi Khusus",
        "type": "Benefit",
        "default_weight": 0.10,
        "description": "Skor kondisi khusus seperti yatim/piatu atau musibah keluarga.",
    },
    "ipk": {
        "label": "IPK",
        "type": "Benefit",
        "default_weight": 0.10,
        "description": "Indeks Prestasi Kumulatif mahasiswa.",
    },
}

CRITERIA_COLUMNS: list[str] = list(CRITERIA_CONFIG.keys())
DEFAULT_WEIGHTS: dict[str, float] = {
    col: float(cfg["default_weight"]) for col, cfg in CRITERIA_CONFIG.items()
}

STATUS_FUNDED = "Layak Didanai"
STATUS_RESERVE = "Cadangan / Tidak Terdanai"


@dataclass
class DSSResult:
    """Container for all DSS pipeline outputs and intermediate TOPSIS matrices."""

    total_pendaftar: int
    lolos_filter: int
    total_darurat: int
    total_reguler: int
    total_tereliminasi: int
    kuota_penerima: int
    kuota_tersedia_topsis: int
    normalized_weights: dict[str, float]
    emergency_df: pd.DataFrame
    ranked_topsis_df: pd.DataFrame
    final_results_df: pd.DataFrame
    eliminated_df: pd.DataFrame
    decision_matrix_df: pd.DataFrame
    normalized_matrix_df: pd.DataFrame
    weighted_matrix_df: pd.DataFrame
    ideal_solutions_df: pd.DataFrame
    distances_df: pd.DataFrame


def validate_and_prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema columns and normalize types for safe downstream processing."""
    if df is None or df.empty:
        raise ValueError("Dataset kosong. Pastikan file CSV memiliki baris data mahasiswa.")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(
            "Skema CSV tidak sesuai. Kolom wajib yang hilang: " + ", ".join(missing_cols)
        )

    cleaned["nim"] = cleaned["nim"].astype(str).str.strip()
    cleaned["nama_mahasiswa"] = cleaned["nama_mahasiswa"].astype(str).str.strip()
    for str_col in [
        "status_beasiswa_lain",
        "status_darurat",
        "status_validasi_survei",
        "tautan_bukti_gaji",
        "tautan_foto_rumah",
    ]:
        cleaned[str_col] = cleaned[str_col].fillna("").astype(str).str.strip()

    cleaned["semester"] = pd.to_numeric(cleaned["semester"], errors="coerce").fillna(0).astype(int)

    for col in CRITERIA_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().any():
            bad_count = int(cleaned[col].isna().sum())
            raise ValueError(
                f"Kolom kriteria '{col}' mengandung {bad_count} nilai non-numerik atau kosong."
            )

    return cleaned


def normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Auto-normalize user-adjusted weights so they always sum to 1.0."""
    if not weights:
        return DEFAULT_WEIGHTS.copy()

    raw = {
        col: max(0.0, float(weights.get(col, DEFAULT_WEIGHTS[col])))
        for col in CRITERIA_COLUMNS
    }
    total = sum(raw.values())
    if total <= 0.0:
        return DEFAULT_WEIGHTS.copy()

    return {col: val / total for col, val in raw.items()}


def apply_hard_filtering(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Step 1: Hard Filtering & Emergency Priority Separation.

    - Excludes applicants receiving another scholarship (status_beasiswa_lain == 'Ya')
      OR whose survey validation is not 'Valid' (status_validasi_survei != 'Valid').
    - Separates remaining eligible applicants with status_darurat == 'Ya' into the
      'Jalur Prioritas Darurat' list.
    """
    work_df = df.copy()

    reasons: list[str] = []
    for _, row in work_df.iterrows():
        row_reasons: list[str] = []
        if row["status_beasiswa_lain"].lower() == "ya":
            row_reasons.append("Menerima beasiswa lain")
        survey_status = row["status_validasi_survei"]
        if survey_status.lower() != "valid":
            label = survey_status if survey_status else "Kosong"
            row_reasons.append(f"Status validasi survei: {label}")
        reasons.append("; ".join(row_reasons))

    work_df["alasan_eliminasi"] = reasons

    is_eliminated = work_df["alasan_eliminasi"] != ""
    eliminated_df = work_df[is_eliminated].copy().reset_index(drop=True)

    eligible_df = work_df[~is_eliminated].drop(columns=["alasan_eliminasi"]).copy()
    is_emergency = eligible_df["status_darurat"].str.lower() == "ya"

    emergency_df = eligible_df[is_emergency].copy().reset_index(drop=True)
    regular_df = eligible_df[~is_emergency].copy().reset_index(drop=True)

    return emergency_df, regular_df, eliminated_df


def calculate_topsis(
    regular_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Step 2: TOPSIS Calculation on eligible regular candidates.

    Returns ranked candidates along with full intermediate matrices
    (decision, vector-normalized, weighted-normalized, A+/A-, D+/D-, and Ci).
    """
    norm_weights = normalize_weights(weights)

    if regular_df.empty:
        empty_criteria = pd.DataFrame(columns=["nim", "nama_mahasiswa", *CRITERIA_COLUMNS])
        empty_ideal = pd.DataFrame(
            columns=[
                "Kriteria",
                "Kode Kolom",
                "Tipe",
                "Bobot Ternormalisasi",
                "A+ (Ideal Positif)",
                "A- (Ideal Negatif)",
            ]
        )
        empty_distances = pd.DataFrame(
            columns=["peringkat_topsis", "nim", "nama_mahasiswa", "D+", "D-", "preferensi_ci"]
        )
        empty_ranked = regular_df.copy()
        for col in ["D+", "D-", "preferensi_ci", "peringkat_topsis"]:
            empty_ranked[col] = pd.Series(dtype=float if col != "peringkat_topsis" else int)
        return {
            "normalized_weights": norm_weights,
            "ranked_df": empty_ranked,
            "decision_matrix_df": empty_criteria.copy(),
            "normalized_matrix_df": empty_criteria.copy(),
            "weighted_matrix_df": empty_criteria.copy(),
            "ideal_solutions_df": empty_ideal,
            "distances_df": empty_distances,
        }

    id_cols = regular_df[["nim", "nama_mahasiswa"]].reset_index(drop=True)
    x_matrix = regular_df[CRITERIA_COLUMNS].to_numpy(dtype=np.float64)

    # 1. Vector Normalization: r_ij = x_ij / sqrt(sum(x_ij^2))
    col_norms = np.sqrt(np.sum(np.square(x_matrix), axis=0))
    safe_norms = np.where(col_norms == 0.0, 1.0, col_norms)
    r_matrix = x_matrix / safe_norms

    # 2. Weighted Normalized Matrix: v_ij = w_j * r_ij
    weight_vector = np.array([norm_weights[col] for col in CRITERIA_COLUMNS], dtype=np.float64)
    v_matrix = r_matrix * weight_vector

    # 3. Ideal Positive (A+) and Ideal Negative (A-) Solutions
    ideal_pos = np.zeros(len(CRITERIA_COLUMNS), dtype=np.float64)
    ideal_neg = np.zeros(len(CRITERIA_COLUMNS), dtype=np.float64)
    for idx, col in enumerate(CRITERIA_COLUMNS):
        col_vals = v_matrix[:, idx]
        if CRITERIA_CONFIG[col]["type"] == "Cost":
            ideal_pos[idx] = np.min(col_vals)
            ideal_neg[idx] = np.max(col_vals)
        else:
            ideal_pos[idx] = np.max(col_vals)
            ideal_neg[idx] = np.min(col_vals)

    # 4. Euclidean Distances (D+ and D-)
    d_plus = np.sqrt(np.sum(np.square(v_matrix - ideal_pos), axis=1))
    d_minus = np.sqrt(np.sum(np.square(v_matrix - ideal_neg), axis=1))

    # 5. Preference Score: Ci = D- / (D+ + D-)
    denom = d_plus + d_minus
    fallback_score = 1.0 if len(regular_df) == 1 else 0.0
    c_score = np.where(denom == 0.0, fallback_score, d_minus / np.where(denom == 0.0, 1.0, denom))

    # Build intermediate audit DataFrames aligned strictly by candidate row order
    decision_matrix_df = pd.concat(
        [id_cols, pd.DataFrame(x_matrix, columns=CRITERIA_COLUMNS)],
        axis=1,
    )
    normalized_matrix_df = pd.concat(
        [id_cols, pd.DataFrame(r_matrix, columns=CRITERIA_COLUMNS)],
        axis=1,
    )
    weighted_matrix_df = pd.concat(
        [id_cols, pd.DataFrame(v_matrix, columns=CRITERIA_COLUMNS)],
        axis=1,
    )

    ideal_solutions_df = pd.DataFrame(
        {
            "Kriteria": [CRITERIA_CONFIG[col]["label"] for col in CRITERIA_COLUMNS],
            "Kode Kolom": CRITERIA_COLUMNS,
            "Tipe": [CRITERIA_CONFIG[col]["type"] for col in CRITERIA_COLUMNS],
            "Bobot Ternormalisasi": [norm_weights[col] for col in CRITERIA_COLUMNS],
            "A+ (Ideal Positif)": ideal_pos,
            "A- (Ideal Negatif)": ideal_neg,
        }
    )

    ranked_df = regular_df.copy().reset_index(drop=True)
    ranked_df["D+"] = d_plus
    ranked_df["D-"] = d_minus
    ranked_df["preferensi_ci"] = c_score

    ranked_df = ranked_df.sort_values(
        by=["preferensi_ci", "penghasilan_ortu", "ipk", "nim"],
        ascending=[False, True, False, True],
    ).reset_index(drop=True)
    ranked_df["peringkat_topsis"] = np.arange(1, len(ranked_df) + 1)

    distances_df = ranked_df[
        ["peringkat_topsis", "nim", "nama_mahasiswa", "D+", "D-", "preferensi_ci"]
    ].copy()

    return {
        "normalized_weights": norm_weights,
        "ranked_df": ranked_df,
        "decision_matrix_df": decision_matrix_df,
        "normalized_matrix_df": normalized_matrix_df,
        "weighted_matrix_df": weighted_matrix_df,
        "ideal_solutions_df": ideal_solutions_df,
        "distances_df": distances_df,
    }


def allocate_quota(
    emergency_df: pd.DataFrame,
    ranked_topsis_df: pd.DataFrame,
    kuota_penerima: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """
    Allocate scholarship quota:
    1. First allocate slots to 'Jalur Prioritas Darurat'.
    2. Fill remaining slots from highest TOPSIS Preference Score (Ci).
    3. Mark final status as 'Layak Didanai' or 'Cadangan / Tidak Terdanai'.
    """
    quota = max(0, int(kuota_penerima))

    em_df = emergency_df.copy().reset_index(drop=True)
    if not em_df.empty:
        em_df["jalur_seleksi"] = "Prioritas Darurat"
        em_df["peringkat_jalur"] = np.arange(1, len(em_df) + 1)
        em_df["preferensi_ci"] = np.nan
        em_df["status_penerimaan"] = [
            STATUS_FUNDED if idx < quota else STATUS_RESERVE for idx in range(len(em_df))
        ]
    else:
        em_df["jalur_seleksi"] = pd.Series(dtype=str)
        em_df["peringkat_jalur"] = pd.Series(dtype=int)
        em_df["preferensi_ci"] = pd.Series(dtype=float)
        em_df["status_penerimaan"] = pd.Series(dtype=str)

    kuota_tersedia_topsis = max(0, quota - len(em_df))

    reg_df = ranked_topsis_df.copy().reset_index(drop=True)
    if not reg_df.empty:
        reg_df["jalur_seleksi"] = "Reguler (TOPSIS)"
        reg_df["peringkat_jalur"] = reg_df["peringkat_topsis"]
        reg_df["status_penerimaan"] = [
            STATUS_FUNDED if idx < kuota_tersedia_topsis else STATUS_RESERVE
            for idx in range(len(reg_df))
        ]
    else:
        reg_df["jalur_seleksi"] = pd.Series(dtype=str)
        reg_df["peringkat_jalur"] = pd.Series(dtype=int)
        reg_df["status_penerimaan"] = pd.Series(dtype=str)

    export_cols = [
        "nim",
        "nama_mahasiswa",
        "semester",
        "jalur_seleksi",
        "peringkat_jalur",
        "status_darurat",
        "penghasilan_ortu",
        "jumlah_tanggungan",
        "skor_aset_rumah",
        "skor_kondisi_khusus",
        "ipk",
        "preferensi_ci",
        "status_penerimaan",
        "tautan_bukti_gaji",
        "tautan_foto_rumah",
    ]
    frames = [frame[export_cols] for frame in (em_df, reg_df) if not frame.empty]
    if frames:
        final_results_df = pd.concat(frames, axis=0, ignore_index=True)
    else:
        final_results_df = pd.DataFrame(columns=export_cols)

    return em_df, reg_df, final_results_df, kuota_tersedia_topsis


def run_dss_pipeline(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    kuota_penerima: int = 15,
) -> DSSResult:
    """Execute the complete Hybrid Filtering + TOPSIS + Quota Allocation pipeline."""
    prepared_df = validate_and_prepare_dataframe(df)
    emergency_df, regular_df, eliminated_df = apply_hard_filtering(prepared_df)
    topsis_out = calculate_topsis(regular_df, weights=weights)
    em_allocated, reg_allocated, final_results_df, kuota_topsis = allocate_quota(
        emergency_df=emergency_df,
        ranked_topsis_df=topsis_out["ranked_df"],
        kuota_penerima=kuota_penerima,
    )

    total_pendaftar = len(prepared_df)
    lolos_filter = len(em_allocated) + len(reg_allocated)

    return DSSResult(
        total_pendaftar=total_pendaftar,
        lolos_filter=lolos_filter,
        total_darurat=len(em_allocated),
        total_reguler=len(reg_allocated),
        total_tereliminasi=len(eliminated_df),
        kuota_penerima=max(0, int(kuota_penerima)),
        kuota_tersedia_topsis=kuota_topsis,
        normalized_weights=topsis_out["normalized_weights"],
        emergency_df=em_allocated,
        ranked_topsis_df=reg_allocated,
        final_results_df=final_results_df,
        eliminated_df=eliminated_df,
        decision_matrix_df=topsis_out["decision_matrix_df"],
        normalized_matrix_df=topsis_out["normalized_matrix_df"],
        weighted_matrix_df=topsis_out["weighted_matrix_df"],
        ideal_solutions_df=topsis_out["ideal_solutions_df"],
        distances_df=topsis_out["distances_df"],
    )

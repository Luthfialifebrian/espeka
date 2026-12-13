"""
Streamlit UI for the Decision Support System (DSS):
Seleksi Penerima Bantuan UKT Departemen Forensik HIMATIF.

Features a flat, card-based design with custom CSS, real-time weight
normalization, hybrid filtering, TOPSIS audit transparency, interactive
Plotly charts, and audit trail with clickable evidence links.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dss_engine import (
    CRITERIA_COLUMNS,
    CRITERIA_CONFIG,
    DEFAULT_WEIGHTS,
    STATUS_FUNDED,
    STATUS_RESERVE,
    DSSResult,
    normalize_weights,
    run_dss_pipeline,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_CANDIDATES = [
    BASE_DIR / "dataset_bantuan_ukt_himatif_.csv",
    BASE_DIR / "dataset_bantuan_ukt_himatif.csv",
    BASE_DIR / "dataset_bantuan_ukt_himatif.csv",
]
FALLBACK_GENERATED_CSV = BASE_DIR / "dataset_bantuan_ukt_himatif.csv"


st.set_page_config(
    page_title="SPK Bantuan UKT — Departemen Forensik HIMATIF",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_flat_css() -> None:
    """Apply clean flat card-based design without heavy drop shadows."""
    st.markdown(
        """
        <style>
        :root {
            --bg-app: #F8FAFC;
            --bg-card: #FFFFFF;
            --bg-subtle: #F1F5F9;
            --border-color: #E2E8F0;
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --text-muted: #64748B;
            --accent-blue: #1D4ED8;
            --accent-teal: #0F766E;
            --accent-amber: #B45309;
            --accent-rose: #BE123C;
        }

        .stApp {
            background-color: var(--bg-app);
            color: var(--text-primary);
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        div[data-testid="stExpander"],
        div[data-testid="stDataFrame"],
        div[data-testid="stMetric"],
        .stTabs [data-baseweb="tab-panel"] {
            box-shadow: none !important;
        }

        section[data-testid="stSidebar"] {
            background-color: var(--bg-card);
            border-right: 1px solid var(--border-color);
        }

        .hero-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 4px solid var(--accent-blue);
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--accent-blue);
            margin-bottom: 0.25rem;
        }
        .hero-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .hero-subtitle {
            font-size: 0.9rem;
            color: var(--text-secondary);
            margin: 0;
        }

        .kpi-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--text-muted);
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--text-primary);
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.35rem;
        }
        .kpi-caption {
            font-size: 0.78rem;
            color: var(--text-secondary);
        }
        .kpi-accent-blue { border-top: 3px solid var(--accent-blue); }
        .kpi-accent-teal { border-top: 3px solid var(--accent-teal); }
        .kpi-accent-amber { border-top: 3px solid var(--accent-amber); }
        .kpi-accent-slate { border-top: 3px solid #334155; }

        .section-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
        }
        .section-desc {
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin: 0;
        }

        .weight-box {
            background-color: var(--bg-subtle);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }
        .weight-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
            padding: 0.2rem 0;
            color: var(--text-secondary);
            font-variant-numeric: tabular-nums;
        }
        .weight-row strong {
            color: var(--text-primary);
        }
        .weight-total {
            border-top: 1px solid var(--border-color);
            margin-top: 0.35rem;
            padding-top: 0.35rem;
            font-weight: 700;
            color: var(--accent-teal);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 0.35rem;
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            padding: 0.5rem 0.95rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: var(--text-secondary);
            background-color: transparent;
            border: none;
        }
        .stTabs [aria-selected="true"] {
            background-color: #EFF6FF !important;
            color: var(--accent-blue) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        div[data-testid="stExpander"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_rupiah(value: float | int) -> str:
    """Format numeric currency as Indonesian Rupiah."""
    return f"Rp {int(round(value)):,}".replace(",", ".")


def generate_fallback_dataset(target_path: Path) -> pd.DataFrame:
    """Generate a fallback 300-row dataset if no local CSV exists."""
    rng = np.random.default_rng(42)
    n = 300
    nims = [f"130122{str(i).zfill(4)}" for i in range(1, n + 1)]
    first_names = [
        "Ahmad", "Muhammad", "Siti", "Nurul", "Dewi", "Rizki", "Fajar", "Putri", "Dian", "Reza",
        "Andi", "Surya", "Intan", "Budi", "Sari", "Bayu", "Ayu", "Dimas", "Fitri", "Eko",
    ]
    last_names = [
        "Pratama", "Hidayat", "Wijaya", "Santoso", "Lestari", "Kusuma", "Nugroho", "Rahmawati",
        "Utami", "Saputra", "Rahman", "Fauzi", "Hasan", "Permana", "Wahyudi",
    ]
    names = [f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(n)]
    df_init = pd.DataFrame(
        {
            "nim": nims,
            "nama_mahasiswa": names,
            "semester": rng.choice([2, 4, 6, 8], size=n, p=[0.2, 0.3, 0.3, 0.2]),
            "status_beasiswa_lain": rng.choice(["Ya", "Tidak"], size=n, p=[0.1, 0.9]),
            "status_darurat": rng.choice(["Ya", "Tidak"], size=n, p=[0.15, 0.85]),
            "status_validasi_survei": rng.choice(
                ["Valid", "Menunggu", "Ditolak"], size=n, p=[0.80, 0.12, 0.08]
            ),
            "tautan_bukti_gaji": [
                f"https://drive.himatif.org/bukti_gaji/{nim}.pdf" for nim in nims
            ],
            "tautan_foto_rumah": [
                f"https://drive.himatif.org/foto_rumah/{nim}.jpg" for nim in nims
            ],
            "penghasilan_ortu": rng.integers(5, 80, size=n) * 100000,
            "jumlah_tanggungan": rng.choice(
                [1, 2, 3, 4, 5, 6], size=n, p=[0.1, 0.3, 0.3, 0.15, 0.1, 0.05]
            ),
            "skor_aset_rumah": rng.integers(20, 95, size=n),
            "skor_kondisi_khusus": rng.choice(
                [0, 25, 50, 75, 100], size=n, p=[0.5, 0.2, 0.15, 0.10, 0.05]
            ),
            "ipk": np.round(rng.uniform(2.70, 3.95, size=n), 2),
        }
    )
    df_init.to_csv(target_path, index=False)
    return df_init


def find_default_dataset() -> Path | None:
    """Locate the local default dataset CSV in the workspace."""
    for candidate in DEFAULT_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def style_status_badge(val: Any) -> str:
    """Return flat color-coded badge styling for final allocation status."""
    if val == STATUS_FUNDED:
        return "background-color: #DCFCE7; color: #166534; font-weight: 600;"
    if val == STATUS_RESERVE:
        return "background-color: #F1F5F9; color: #475569; font-weight: 500;"
    return ""


def render_kpi_card(label: str, value: int, caption: str, accent_class: str) -> None:
    """Render a flat KPI summary card."""
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value:,}</div>
            <div class="kpi-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[pd.DataFrame | None, str, int, dict[str, float]]:
    """Render sidebar controls and return loaded DataFrame, source label, quota, and weights."""
    with st.sidebar:
        st.markdown("### Panel Kontrol Seleksi")
        st.caption("Departemen Forensik HIMATIF")

        uploaded_file = st.file_uploader(
            "Unggah Dataset CSV (Opsional)",
            type=["csv"],
            help="Unggah file CSV dengan skema yang sama untuk menggantikan dataset default.",
        )

        raw_df: pd.DataFrame | None = None
        source_label = ""

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                source_label = f"File unggahan: `{uploaded_file.name}`"
            except Exception as exc:
                st.error(f"Gagal membaca file CSV unggahan: {exc}")
                return None, "", 15, DEFAULT_WEIGHTS.copy()
        else:
            default_path = find_default_dataset()
            if default_path is not None:
                raw_df = pd.read_csv(default_path)
                source_label = f"Dataset lokal: `{default_path.name}`"
            else:
                raw_df = generate_fallback_dataset(FALLBACK_GENERATED_CSV)
                source_label = f"Dataset fallback: `{FALLBACK_GENERATED_CSV.name}`"

        st.success(f"{source_label} ({len(raw_df)} baris)")

        st.divider()
        kuota_penerima = int(
            st.number_input(
                "Kuota Penerima Bantuan (`kuota_penerima`)",
                min_value=0,
                max_value=max(1000, len(raw_df)),
                value=15,
                step=1,
                help="Kuota diprioritaskan untuk Jalur Darurat terlebih dahulu, sisanya dialokasikan via TOPSIS.",
            )
        )

        st.divider()
        header_col, btn_col = st.columns([1.4, 1.0])
        with header_col:
            st.markdown("#### Bobot Kriteria")
        with btn_col:
            if st.button("Reset Default", width="stretch"):
                for col in CRITERIA_COLUMNS:
                    st.session_state[f"weight_{col}"] = DEFAULT_WEIGHTS[col]
                st.rerun()

        raw_weights: dict[str, float] = {}
        for col in CRITERIA_COLUMNS:
            cfg = CRITERIA_CONFIG[col]
            key = f"weight_{col}"
            if key not in st.session_state:
                st.session_state[key] = float(cfg["default_weight"])

            badge_type = "Cost" if cfg["type"] == "Cost" else "Benefit"
            raw_weights[col] = st.slider(
                f"{cfg['label']} ({badge_type})",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                key=key,
                help=cfg["description"],
            )

        norm_weights = normalize_weights(raw_weights)
        raw_sum = sum(raw_weights.values())

        rows_html = ""
        for col in CRITERIA_COLUMNS:
            label = CRITERIA_CONFIG[col]["label"]
            w_norm = norm_weights[col]
            rows_html += (
                f"<div class='weight-row'>"
                f"<span>{label}</span>"
                f"<strong>{w_norm:.3f} ({w_norm * 100:.1f}%)</strong>"
                f"</div>"
            )

        fallback_note = ""
        if raw_sum <= 0:
            fallback_note = (
                "<div style='font-size:0.75rem;color:#B45309;margin-top:0.3rem;'>"
                "Total bobot 0; menggunakan bobot default secara otomatis.</div>"
            )

        st.markdown(
            f"""
            <div class="weight-box">
                <div style="font-size:0.75rem;font-weight:700;color:#334155;margin-bottom:0.35rem;">
                    Auto-Normalisasi Real-Time (Σw = 1.00)
                </div>
                {rows_html}
                <div class="weight-row weight-total">
                    <span>Total Bobot Ternormalisasi</span>
                    <span>{sum(norm_weights.values()):.3f} (100.0%)</span>
                </div>
                <div style="font-size:0.73rem;color:#64748B;margin-top:0.25rem;">
                    Jumlah input slider mentah: {raw_sum:.2f}
                </div>
                {fallback_note}
            </div>
            """,
            unsafe_allow_html=True,
        )

    return raw_df, source_label, kuota_penerima, raw_weights


def render_tab_results(result: DSSResult) -> None:
    """Tab 1: Jalur Prioritas Darurat, TOPSIS Ranking, Search/Filter, and CSV Export."""
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">1. Jalur Prioritas Darurat (Bypass TOPSIS)</div>
            <p class="section-desc">
                Mahasiswa yang lolos verifikasi survei & bebas beasiswa lain dengan status darurat <b>Ya</b>
                mendapatkan alokasi kuota prioritas utama sebelum seleksi peringkat TOPSIS.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.emergency_df.empty:
        st.info("Tidak ada pendaftar yang memenuhi syarat pada Jalur Prioritas Darurat.")
    else:
        em_display = result.emergency_df[
            [
                "peringkat_jalur",
                "nim",
                "nama_mahasiswa",
                "semester",
                "penghasilan_ortu",
                "jumlah_tanggungan",
                "skor_aset_rumah",
                "skor_kondisi_khusus",
                "ipk",
                "status_penerimaan",
            ]
        ].copy()
        em_display["penghasilan_ortu"] = em_display["penghasilan_ortu"].apply(format_rupiah)
        em_display = em_display.rename(
            columns={
                "peringkat_jalur": "No. Prioritas",
                "nim": "NIM",
                "nama_mahasiswa": "Nama Mahasiswa",
                "semester": "Semester",
                "penghasilan_ortu": "Penghasilan Ortu",
                "jumlah_tanggungan": "Tanggungan",
                "skor_aset_rumah": "Skor Aset",
                "skor_kondisi_khusus": "Kondisi Khusus",
                "ipk": "IPK",
                "status_penerimaan": "Status Akhir",
            }
        )
        styled_em = em_display.style.map(style_status_badge, subset=["Status Akhir"]).format(
            {"IPK": "{:.2f}"}
        )
        st.dataframe(styled_em, width="stretch", hide_index=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">2. Peringkat Seleksi Reguler (Metode TOPSIS)</div>
            <p class="section-desc">
                Dari total kuota <b>{result.kuota_penerima}</b> penerima, sebanyak <b>{min(result.kuota_penerima, result.total_darurat)}</b>
                slot dialokasikan ke Jalur Prioritas Darurat dan <b>{result.kuota_tersedia_topsis}</b> slot tersisa diisi oleh
                peringkat teratas skor preferensi TOPSIS (<i>C<sub>i</sub></i>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filter_col1, filter_col2, export_col = st.columns([2.2, 1.3, 1.2])
    with filter_col1:
        search_query = st.text_input(
            "Cari Kandidat (NIM atau Nama)",
            placeholder="Ketik NIM atau nama mahasiswa...",
            key="search_topsis",
        ).strip()
    with filter_col2:
        status_filter = st.selectbox(
            "Filter Status",
            options=["Semua Status", STATUS_FUNDED, STATUS_RESERVE],
            key="status_filter_topsis",
        )
    with export_col:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        csv_bytes = result.final_results_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Unduh Hasil Seleksi (CSV)",
            data=csv_bytes,
            file_name="hasil_seleksi_bantuan_ukt_himatif.csv",
            mime="text/csv",
            width="stretch",
        )

    if result.ranked_topsis_df.empty:
        st.info("Tidak ada kandidat reguler yang memenuhi filter untuk dihitung dengan TOPSIS.")
        return

    filtered_df = result.ranked_topsis_df.copy()
    if search_query:
        mask = filtered_df["nim"].str.contains(search_query, case=False, na=False) | filtered_df[
            "nama_mahasiswa"
        ].str.contains(search_query, case=False, na=False)
        filtered_df = filtered_df[mask]

    if status_filter != "Semua Status":
        filtered_df = filtered_df[filtered_df["status_penerimaan"] == status_filter]

    st.caption(f"Menampilkan {len(filtered_df)} dari {len(result.ranked_topsis_df)} kandidat reguler.")

    if filtered_df.empty:
        st.warning("Tidak ada kandidat yang cocok dengan kriteria pencarian/filter.")
        return

    topsis_display = filtered_df[
        [
            "peringkat_topsis",
            "nim",
            "nama_mahasiswa",
            "semester",
            "penghasilan_ortu",
            "jumlah_tanggungan",
            "skor_aset_rumah",
            "skor_kondisi_khusus",
            "ipk",
            "preferensi_ci",
            "status_penerimaan",
        ]
    ].copy()
    topsis_display["penghasilan_ortu"] = topsis_display["penghasilan_ortu"].apply(format_rupiah)
    topsis_display = topsis_display.rename(
        columns={
            "peringkat_topsis": "Peringkat",
            "nim": "NIM",
            "nama_mahasiswa": "Nama Mahasiswa",
            "semester": "Semester",
            "penghasilan_ortu": "Penghasilan Ortu",
            "jumlah_tanggungan": "Tanggungan",
            "skor_aset_rumah": "Skor Aset",
            "skor_kondisi_khusus": "Kondisi Khusus",
            "ipk": "IPK",
            "preferensi_ci": "Skor TOPSIS (Ci)",
            "status_penerimaan": "Status Akhir",
        }
    )

    styled_topsis = topsis_display.style.map(style_status_badge, subset=["Status Akhir"]).format(
        {
            "IPK": "{:.2f}",
            "Skor TOPSIS (Ci)": "{:.6f}",
        }
    )
    st.dataframe(styled_topsis, width="stretch", hide_index=True, height=480)


def render_tab_transparency(result: DSSResult) -> None:
    """Tab 2: Step-by-step TOPSIS intermediate matrices for auditability."""
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Transparansi Perhitungan Matematis TOPSIS</div>
            <p class="section-desc">
                Seluruh tahapan matriks antara pada kandidat reguler ditampilkan secara terbuka untuk keperluan
                audit Departemen Forensik HIMATIF.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.ranked_topsis_df.empty:
        st.info("Belum ada data kandidat reguler untuk menampilkan perhitungan TOPSIS.")
        return

    with st.expander("Langkah 1 — Matriks Keputusan Awal (X)", expanded=False):
        st.caption("Nilai mentah lima kriteria untuk seluruh kandidat reguler yang lolos tahap hard filtering.")
        st.dataframe(
            result.decision_matrix_df.style.format(
                {
                    "penghasilan_ortu": "{:,.0f}",
                    "jumlah_tanggungan": "{:.0f}",
                    "skor_aset_rumah": "{:.0f}",
                    "skor_kondisi_khusus": "{:.0f}",
                    "ipk": "{:.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Langkah 2 — Matriks Ternormalisasi Vektor (R)", expanded=False):
        st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{i=1}^{m} x_{ij}^2}}")
        format_r = {col: "{:.6f}" for col in CRITERIA_COLUMNS}
        st.dataframe(
            result.normalized_matrix_df.style.format(format_r),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Langkah 3 — Matriks Ternormalisasi Terbobot (V)", expanded=False):
        st.latex(r"v_{ij} = w_j \cdot r_{ij}")
        format_v = {col: "{:.6f}" for col in CRITERIA_COLUMNS}
        st.dataframe(
            result.weighted_matrix_df.style.format(format_v),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Langkah 4 — Solusi Ideal Positif (A+) & Solusi Ideal Negatif (A-)", expanded=True):
        st.markdown(
            "- Kriteria **Benefit**: $A^+ = \\max(v_{ij})$, $A^- = \\min(v_{ij})$\n"
            "- Kriteria **Cost** (`penghasilan_ortu`): $A^+ = \\min(v_{ij})$, $A^- = \\max(v_{ij})$"
        )
        st.dataframe(
            result.ideal_solutions_df.style.format(
                {
                    "Bobot Ternormalisasi": "{:.4f}",
                    "A+ (Ideal Positif)": "{:.6f}",
                    "A- (Ideal Negatif)": "{:.6f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Langkah 5 — Jarak Euclidean (D+, D-) & Skor Preferensi (Ci)", expanded=True):
        st.latex(
            r"D_i^+ = \sqrt{\sum_{j=1}^{n}(v_{ij} - A_j^+)^2}, \quad "
            r"D_i^- = \sqrt{\sum_{j=1}^{n}(v_{ij} - A_j^-)^2}, \quad "
            r"C_i = \frac{D_i^-}{D_i^+ + D_i^-}"
        )
        dist_display = result.distances_df.rename(
            columns={
                "peringkat_topsis": "Peringkat",
                "nim": "NIM",
                "nama_mahasiswa": "Nama Mahasiswa",
                "D+": "Jarak Ideal Positif (D+)",
                "D-": "Jarak Ideal Negatif (D-)",
                "preferensi_ci": "Skor Preferensi (Ci)",
            }
        )
        st.dataframe(
            dist_display.style.format(
                {
                    "Jarak Ideal Positif (D+)": "{:.6f}",
                    "Jarak Ideal Negatif (D-)": "{:.6f}",
                    "Skor Preferensi (Ci)": "{:.6f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def render_tab_visualizations(result: DSSResult) -> None:
    """Tab 3: Interactive Plotly Top 20 Bar Chart + Top Candidate Radar Chart."""
    if result.ranked_topsis_df.empty:
        st.info("Tidak ada data kandidat reguler untuk divisualisasikan.")
        return

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Top 20 Skor Preferensi TOPSIS (C<sub>i</sub>) vs Batas Kuota</div>
            <p class="section-desc">
                Membandingkan 20 kandidat reguler teratas beserta garis batas kuota TOPSIS yang tersedia.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top20 = result.ranked_topsis_df.head(20).copy()
    top20["label_bar"] = "#" + top20["peringkat_topsis"].astype(str) + " " + top20["nama_mahasiswa"]
    colors = [
        "#0F766E" if status == STATUS_FUNDED else "#94A3B8"
        for status in top20["status_penerimaan"]
    ]

    fig_bar = go.Figure()
    fig_bar.add_trace(
        go.Bar(
            x=top20["label_bar"],
            y=top20["preferensi_ci"],
            marker_color=colors,
            text=top20["preferensi_ci"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            customdata=np.stack(
                [top20["nim"], top20["status_penerimaan"], top20["penghasilan_ortu"], top20["ipk"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "NIM: %{customdata[0]}<br>"
                "Skor C<sub>i</sub>: %{y:.6f}<br>"
                "Status: %{customdata[1]}<br>"
                "Penghasilan Ortu: Rp %{customdata[2]:,.0f}<br>"
                "IPK: %{customdata[3]:.2f}<extra></extra>"
            ),
        )
    )

    quota_topsis = result.kuota_tersedia_topsis
    if 0 < quota_topsis <= len(top20):
        cutoff_score = float(top20.iloc[quota_topsis - 1]["preferensi_ci"])
        fig_bar.add_hline(
            y=cutoff_score,
            line_dash="dash",
            line_color="#BE123C",
            line_width=2,
            annotation_text=f"Batas Kuota TOPSIS (Rank #{quota_topsis}: Ci = {cutoff_score:.4f})",
            annotation_position="top right",
            annotation_font=dict(color="#BE123C", size=12),
        )
        if quota_topsis < len(top20):
            fig_bar.add_vline(
                x=quota_topsis - 0.5,
                line_dash="dot",
                line_color="#BE123C",
                line_width=1.5,
            )
    elif quota_topsis == 0:
        fig_bar.add_annotation(
            xref="paper",
            yref="paper",
            x=0.5,
            y=1.08,
            text="Kuota TOPSIS = 0 (seluruh kuota terserap Jalur Prioritas Darurat)",
            showarrow=False,
            font=dict(color="#B45309", size=12),
        )

    max_ci = float(top20["preferensi_ci"].max()) if not top20.empty else 1.0
    fig_bar.update_layout(
        height=440,
        margin=dict(l=20, r=20, t=45, b=110),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(
            title="",
            tickangle=-35,
            showgrid=False,
            linecolor="#CBD5E1",
        ),
        yaxis=dict(
            title="Skor Preferensi (Ci)",
            range=[0, min(1.12, max(0.2, max_ci * 1.18))],
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
        ),
        showlegend=False,
    )
    st.plotly_chart(fig_bar, width="stretch")

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Radar Chart: Kandidat Peringkat #1 vs Solusi Ideal Positif (A+)</div>
            <p class="section-desc">
                Memvisualisasikan kedekatan profil kandidat terbaik terhadap Solusi Ideal Positif (A+) pada kelima kriteria.
                Skala radar dinormalisasi ke indeks pencapaian ideal (0% = A-, 100% = A+) dengan nilai terbobot asli (<i>v<sub>ij</sub></i>) pada tooltip.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_candidate = result.ranked_topsis_df.iloc[0]
    top_nim = top_candidate["nim"]
    top_nama = top_candidate["nama_mahasiswa"]

    weighted_row = result.weighted_matrix_df[result.weighted_matrix_df["nim"] == top_nim].iloc[0]
    ideal_df = result.ideal_solutions_df

    categories: list[str] = []
    candidate_pct: list[float] = []
    ideal_pct: list[float] = []
    cand_v_vals: list[float] = []
    ideal_v_vals: list[float] = []

    for idx, col in enumerate(CRITERIA_COLUMNS):
        label = CRITERIA_CONFIG[col]["label"]
        a_pos = float(ideal_df.iloc[idx]["A+ (Ideal Positif)"])
        a_neg = float(ideal_df.iloc[idx]["A- (Ideal Negatif)"])
        v_val = float(weighted_row[col])

        span = abs(a_pos - a_neg)
        if span == 0.0:
            pct = 100.0
        else:
            pct = (1.0 - abs(a_pos - v_val) / span) * 100.0
            pct = max(0.0, min(100.0, pct))

        categories.append(label)
        candidate_pct.append(pct)
        ideal_pct.append(100.0)
        cand_v_vals.append(v_val)
        ideal_v_vals.append(a_pos)

    theta_closed = categories + [categories[0]]
    cand_closed = candidate_pct + [candidate_pct[0]]
    ideal_closed = ideal_pct + [ideal_pct[0]]
    cand_v_closed = cand_v_vals + [cand_v_vals[0]]
    ideal_v_closed = ideal_v_vals + [ideal_v_vals[0]]

    radar_col, info_col = st.columns([1.45, 1.0])
    with radar_col:
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=ideal_closed,
                theta=theta_closed,
                fill="toself",
                fillcolor="rgba(29, 78, 216, 0.08)",
                line=dict(color="#1D4ED8", dash="dash", width=2),
                name="Solusi Ideal Positif (A+)",
                customdata=ideal_v_closed,
                hovertemplate=(
                    "<b>%{theta}</b><br>"
                    "Target A+: 100.0%<br>"
                    "Nilai v<sub>ij</sub> A+: %{customdata:.6f}<extra></extra>"
                ),
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=cand_closed,
                theta=theta_closed,
                fill="toself",
                fillcolor="rgba(15, 118, 110, 0.22)",
                line=dict(color="#0F766E", width=2.5),
                name=f"Peringkat #1: {top_nama}",
                customdata=cand_v_closed,
                hovertemplate=(
                    "<b>%{theta}</b><br>"
                    "Kedekatan ke A+: %{r:.1f}%<br>"
                    "Nilai v<sub>ij</sub> Kandidat: %{customdata:.6f}<extra></extra>"
                ),
            )
        )
        fig_radar.update_layout(
            height=420,
            margin=dict(l=55, r=55, t=40, b=40),
            paper_bgcolor="#FFFFFF",
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(
                    visible=True,
                    range=[0, 108],
                    ticksuffix="%",
                    gridcolor="#E2E8F0",
                    linecolor="#CBD5E1",
                ),
                angularaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1"),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_radar, width="stretch")

    with info_col:
        st.markdown(f"#### Profil Peringkat #1: {top_nama}")
        st.caption(f"NIM: `{top_nim}` | Skor Preferensi `Ci`: **{top_candidate['preferensi_ci']:.6f}**")
        comparison_df = pd.DataFrame(
            {
                "Kriteria": categories,
                "Nilai Asli": [
                    format_rupiah(top_candidate["penghasilan_ortu"]),
                    f"{int(top_candidate['jumlah_tanggungan'])}",
                    f"{int(top_candidate['skor_aset_rumah'])}",
                    f"{int(top_candidate['skor_kondisi_khusus'])}",
                    f"{top_candidate['ipk']:.2f}",
                ],
                "v_ij Kandidat": [f"{v:.5f}" for v in cand_v_vals],
                "Target A+": [f"{v:.5f}" for v in ideal_v_vals],
                "Kedekatan": [f"{p:.1f}%" for p in candidate_pct],
            }
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)


def render_tab_audit(result: DSSResult) -> None:
    """Tab 4: Rejected/Unverified applicants with exclusion reasons & clickable evidence links."""
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Data Tereliminasi & Jejak Audit Verifikasi</div>
            <p class="section-desc">
                Daftar pendaftar yang gugur pada tahap <i>Hard Filtering</i> karena menerima beasiswa lain
                atau status validasi survei belum berstatus <b>Valid</b>, lengkap dengan tautan bukti untuk audit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.eliminated_df.empty:
        st.success("Seluruh pendaftar lolos tahap Hard Filtering tanpa ada data yang tereliminasi.")
        return

    col1, col2 = st.columns([2, 1.4])
    with col1:
        audit_search = st.text_input(
            "Cari Data Tereliminasi (NIM / Nama)",
            placeholder="Ketik NIM atau nama...",
            key="search_audit",
        ).strip()
    with col2:
        reason_filter = st.selectbox(
            "Filter Alasan Eliminasi",
            options=[
                "Semua Alasan",
                "Menerima beasiswa lain",
                "Status validasi survei: Menunggu",
                "Status validasi survei: Ditolak",
            ],
            key="reason_filter_audit",
        )

    audit_df = result.eliminated_df.copy()
    if audit_search:
        mask = audit_df["nim"].str.contains(audit_search, case=False, na=False) | audit_df[
            "nama_mahasiswa"
        ].str.contains(audit_search, case=False, na=False)
        audit_df = audit_df[mask]

    if reason_filter != "Semua Alasan":
        audit_df = audit_df[audit_df["alasan_eliminasi"].str.contains(reason_filter, case=False, na=False)]

    st.caption(f"Menampilkan {len(audit_df)} dari {len(result.eliminated_df)} pendaftar tereliminasi.")

    audit_display = audit_df[
        [
            "nim",
            "nama_mahasiswa",
            "semester",
            "status_beasiswa_lain",
            "status_validasi_survei",
            "status_darurat",
            "alasan_eliminasi",
            "tautan_bukti_gaji",
            "tautan_foto_rumah",
        ]
    ].copy()

    st.dataframe(
        audit_display,
        width="stretch",
        hide_index=True,
        height=480,
        column_config={
            "nim": st.column_config.TextColumn("NIM"),
            "nama_mahasiswa": st.column_config.TextColumn("Nama Mahasiswa"),
            "semester": st.column_config.NumberColumn("Semester", format="%d"),
            "status_beasiswa_lain": st.column_config.TextColumn("Beasiswa Lain"),
            "status_validasi_survei": st.column_config.TextColumn("Validasi Survei"),
            "status_darurat": st.column_config.TextColumn("Darurat"),
            "alasan_eliminasi": st.column_config.TextColumn("Alasan Eliminasi", width="large"),
            "tautan_bukti_gaji": st.column_config.LinkColumn(
                "Bukti Gaji",
                display_text="Buka Bukti Gaji",
            ),
            "tautan_foto_rumah": st.column_config.LinkColumn(
                "Foto Rumah",
                display_text="Buka Foto Rumah",
            ),
        },
    )


def main() -> None:
    inject_flat_css()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Decision Support System • Hybrid Filtering &amp; TOPSIS</div>
            <h1 class="hero-title">Seleksi Penerima Bantuan UKT Departemen Forensik HIMATIF</h1>
            <p class="hero-subtitle">
                Sistem Pendukung Keputusan berbasis pemfilteran kriteria wajib, prioritas kondisi darurat,
                dan pemeringkatan multikriteria TOPSIS dengan auditabilitas penuh.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    raw_df, _, kuota_penerima, raw_weights = render_sidebar()
    if raw_df is None:
        st.stop()

    try:
        result = run_dss_pipeline(raw_df, weights=raw_weights, kuota_penerima=kuota_penerima)
    except ValueError as err:
        st.error(f"Kesalahan validasi data: {err}")
        st.stop()
    except Exception as exc:
        st.error(f"Terjadi kesalahan saat memproses perhitungan SPK: {exc}")
        st.stop()

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        render_kpi_card(
            "Total Pendaftar",
            result.total_pendaftar,
            f"{result.total_tereliminasi} tereliminasi hard filter",
            "kpi-accent-slate",
        )
    with kpi2:
        render_kpi_card(
            "Lolos Validasi & Filter",
            result.lolos_filter,
            f"{result.total_reguler} kandidat reguler TOPSIS",
            "kpi-accent-blue",
        )
    with kpi3:
        render_kpi_card(
            "Jalur Prioritas Darurat",
            result.total_darurat,
            "Bypass TOPSIS (prioritas alokasi utama)",
            "kpi-accent-amber",
        )
    with kpi4:
        render_kpi_card(
            "Kuota Tersedia untuk TOPSIS",
            result.kuota_tersedia_topsis,
            f"Dari total kuota {result.kuota_penerima} penerima",
            "kpi-accent-teal",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Hasil Seleksi & Alokasi Kuota",
            "Transparansi Perhitungan TOPSIS",
            "Visualisasi Data",
            "Data Tereliminasi & Audit",
        ]
    )

    with tab1:
        render_tab_results(result)
    with tab2:
        render_tab_transparency(result)
    with tab3:
        render_tab_visualizations(result)
    with tab4:
        render_tab_audit(result)


if __name__ == "__main__":
    main()

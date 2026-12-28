import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def _buat_grafik_rata_rata(df):
    rata = df.groupby("status")[["jam_belajar", "kehadiran"]].mean()
    urut = ["Tidak Lulus", "Lulus"]
    warna = ["#DC2626", "#059669"]

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.65), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    konfig = [
        (axes[0], "jam_belajar", "Rata-rata Jam Belajar / minggu", 20.0, "jam"),
        (axes[1], "kehadiran", "Rata-rata Kehadiran (%)", 105.0, "%"),
    ]

    for ax, col, judul, batas_x, satuan in konfig:
        ax.set_facecolor("#FFFFFF")
        nilai = [float(rata.loc[k, col]) for k in urut]
        y_pos = np.arange(len(urut))
        bars = ax.barh(y_pos, nilai, color=warna, height=0.52, edgecolor="none", zorder=3)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(urut, fontsize=9.2, color="#334155")
        ax.set_xlim(0, batas_x)
        ax.set_title(judul, loc="left", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
        ax.grid(axis="x", color="#EEF2F6", linewidth=0.9, zorder=0)
        ax.tick_params(axis="x", labelsize=8.2, colors="#64748B")
        ax.tick_params(axis="y", length=0)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#E2E8F0")

        for bar, val in zip(bars, nilai):
            teks = f"{val:.1f} {satuan}" if satuan == "jam" else f"{val:.1f}{satuan}"
            ax.text(
                val + batas_x * 0.018,
                bar.get_y() + bar.get_height() / 2,
                teks,
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color="#0F172A",
            )

    fig.subplots_adjust(hspace=0.62, left=0.2, right=0.94, top=0.9, bottom=0.1)
    return fig


def render(bundle: dict):
    df = bundle["df"]
    total = len(df)
    n_latih = len(bundle["X_train"])
    n_uji = bundle["total_uji"]
    n_lulus = int((df["status"] == "Lulus").sum())
    n_tidak = int((df["status"] == "Tidak Lulus").sum())
    n_margin = int((df["zona_margin"] == "Dalam Margin ±1").sum())
    pct_lulus = n_lulus / total * 100
    pct_tidak = n_tidak / total * 100

    st.markdown(
        """
        <div class="page-header">
            <div>
                <h1 class="page-title">Ringkasan Monitoring</h1>
                <p class="page-subtitle">Gambaran cepat distribusi kelulusan mahasiswa dan performa model SVM linear yang aktif.</p>
            </div>
            <div class="header-pill">Dataset Simulasi &middot; 80 Mahasiswa</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    kpi_data = [
        (k1, "Total Mahasiswa", f"{total}", f"{n_latih} latih &middot; {n_uji} uji", "navy"),
        (k2, "Status Lulus", f"{n_lulus}", f"{pct_lulus:.1f}% dari dataset", "lulus"),
        (k3, "Tidak Lulus", f"{n_tidak}", f"{pct_tidak:.1f}% perlu perhatian", "tidak"),
        (k4, "Area Margin &plusmn;1", f"{n_margin}", "Dekat garis batas SVM", "warn"),
    ]
    for col, label, val, sub, cls in kpi_data:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value {cls}">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    col_kiri, col_kanan = st.columns([1.35, 1], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Perbandingan Rata-rata Lulus vs Tidak Lulus</div>
                <div class="card-sub">Profil belajar dan kehadiran seluruh 80 mahasiswa pada dataset simulasi</div>
                """,
                unsafe_allow_html=True,
            )
            fig = _buat_grafik_rata_rata(df)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_kanan:
        with st.container(border=True):
            akurasi_pct = bundle["akurasi"] * 100
            sv_total = bundle["sv_total"]
            sv_l = bundle["sv_lulus"]
            sv_tl = bundle["sv_tidak_lulus"]
            st.markdown(
                f"""
                <div class="card-title">Ringkasan Model Aktif</div>
                <div class="card-sub">Konfigurasi SVM dikunci agar hasil evaluasi konsisten</div>
                <div class="spec-list">
                    <div class="spec-row">
                        <span class="spec-key">Algoritma</span>
                        <span class="spec-val">SVC Linear</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Normalisasi</span>
                        <span class="spec-val">StandardScaler</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Parameter</span>
                        <span class="spec-val">C = 1.0</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Akurasi Uji</span>
                        <span class="spec-val">{akurasi_pct:.2f}% ({bundle['benar']}/{n_uji})</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Support Vectors</span>
                        <span class="spec-val">{sv_total} / {n_latih} (L: {sv_l} &middot; TL: {sv_tl})</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Buka Simulasi Prediksi \u2192", type="primary", width="stretch"):
                st.session_state["menu"] = "Prediksi"
                st.rerun()

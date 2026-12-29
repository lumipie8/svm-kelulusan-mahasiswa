import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def _buat_grafik_rata_rata_4fitur(bundle: dict):
    df = bundle["df"]
    cols = bundle["feature_cols"]
    labels_map = bundle["feature_labels"]
    rata = df.groupby("status")[cols].mean()

    nama_fitur = [labels_map[c].replace("Persentase ", "") for c in cols]
    val_lulus = [float(rata.loc["Lulus", c]) for c in cols]
    val_tidak = [float(rata.loc["Tidak Lulus", c]) for c in cols]

    fig, ax = plt.subplots(figsize=(6.4, 3.65), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y = np.arange(len(cols))
    h = 0.34
    b1 = ax.barh(y + h / 2, val_lulus, height=h, color="#059669", label="Lulus", zorder=3)
    b2 = ax.barh(y - h / 2, val_tidak, height=h, color="#DC2626", label="Tidak Lulus", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(nama_fitur, fontsize=9.2, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Rata-rata Skor / Persentase", fontsize=8.8, color="#475569")
    ax.grid(axis="x", color="#EEF2F6", linewidth=0.9, zorder=0)
    ax.tick_params(axis="x", labelsize=8.3, colors="#64748B")
    ax.tick_params(axis="y", length=0)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#E2E8F0")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 1.4,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}",
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.6,
    )
    fig.subplots_adjust(left=0.22, right=0.95, top=0.86, bottom=0.14)
    return fig


def render(bundle: dict):
    df = bundle["df"]
    total = len(df)
    n_latih = len(bundle["X_train"])
    n_uji = bundle["total_uji"]
    n_lulus = int((df["status"] == "Lulus").sum())
    n_tidak = int((df["status"] == "Tidak Lulus").sum())
    n_margin = int((df["zona_margin"] == "Zona Margin (±1)").sum())
    pct_lulus = n_lulus / total * 100
    pct_tidak = n_tidak / total * 100
    pct_margin = n_margin / total * 100

    pill_cls = "" if bundle["is_default"] else "upload"
    pill_text = (
        f"Dataset Default &middot; {total:,} Mahasiswa"
        if bundle["is_default"]
        else f"Upload Aktif: {bundle['source_name']} &middot; {total:,} Data"
    )

    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">Ringkasan Monitoring</h1>
                <p class="page-subtitle">Gambaran cepat distribusi kelulusan dan performa model SVM linear 4 fitur yang sedang aktif.</p>
            </div>
            <div class="header-pill {pill_cls}">{pill_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    kpi_data = [
        (k1, "Total Mahasiswa", f"{total:,}", f"{n_latih:,} latih &middot; {n_uji:,} uji", "navy"),
        (k2, "Status Lulus", f"{n_lulus:,}", f"{pct_lulus:.1f}% dari dataset", "lulus"),
        (k3, "Tidak Lulus", f"{n_tidak:,}", f"{pct_tidak:.1f}% perlu perhatian", "tidak"),
        (k4, "Zona Margin (&plusmn;1)", f"{n_margin:,}", f"{pct_margin:.1f}% dekat garis batas", "warn"),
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

    col_kiri, col_kanan = st.columns([1.32, 1], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-title">Profil Rata-rata 4 Fitur: Lulus vs Tidak Lulus</div>
                <div class="card-sub">Perbandingan seluruh {total:,} mahasiswa pada dataset aktif ({bundle['source_name']})</div>
                """,
                unsafe_allow_html=True,
            )
            fig = _buat_grafik_rata_rata_4fitur(bundle)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_kanan:
        with st.container(border=True):
            akurasi_pct = bundle["akurasi"] * 100
            f1_pct = bundle["f1"] * 100
            sv_total = bundle["sv_total"]
            sv_l = bundle["sv_lulus"]
            sv_tl = bundle["sv_tidak_lulus"]
            st.markdown(
                f"""
                <div class="card-title">Ringkasan Model Aktif</div>
                <div class="card-sub">Model 4 dimensi dengan mapping kelas eksplisit (Lulus = +1)</div>
                <div class="spec-list">
                    <div class="spec-row">
                        <span class="spec-key">Algoritma</span>
                        <span class="spec-val">SVC Linear (C = 1.0)</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Normalisasi</span>
                        <span class="spec-val">StandardScaler</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Jumlah Fitur</span>
                        <span class="spec-val">4 Fitur Akademik</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Akurasi Uji</span>
                        <span class="spec-val">{akurasi_pct:.2f}% ({bundle['benar']}/{n_uji})</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">F1-Score (Lulus)</span>
                        <span class="spec-val">{f1_pct:.2f}%</span>
                    </div>
                    <div class="spec-row">
                        <span class="spec-key">Support Vectors</span>
                        <span class="spec-val">{sv_total} / {n_latih:,} (L: {sv_l} &middot; TL: {sv_tl})</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Buka Prediksi Mandiri \u2192", type="primary", width="stretch"):
                st.session_state["menu"] = "Prediksi Mandiri"
                st.rerun()

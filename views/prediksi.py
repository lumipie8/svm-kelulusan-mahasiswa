import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from svm_model import prediksi_satuan


def _set_skenario(uts: float, uas: float, tugas: float, hadir: int):
    st.session_state["input_uts"] = float(uts)
    st.session_state["input_uas"] = float(uas)
    st.session_state["input_tugas"] = float(tugas)
    st.session_state["input_hadir"] = int(hadir)


def _buat_plot_skor_keputusan(bundle: dict, skor_input: float):
    """Opsi A (1): Posisi skor decision_function input terhadap -1, 0, +1 & populasi."""
    skor_pop = bundle["df"]["skor_margin"].to_numpy()
    x_min = min(-4.5, float(np.percentile(skor_pop, 1)) - 0.5, skor_input - 0.8)
    x_max = max(4.5, float(np.percentile(skor_pop, 99)) + 0.5, skor_input + 0.8)
    x_min = max(x_min, -9.0)
    x_max = min(x_max, 9.0)

    fig, ax = plt.subplots(figsize=(7.6, 2.55), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Zona warna latar
    ax.axvspan(x_min, -1.0, color="#FEE2E2", alpha=0.52, zorder=0)
    ax.axvspan(-1.0, 1.0, color="#FEF3C7", alpha=0.55, zorder=0)
    ax.axvspan(1.0, x_max, color="#D1FAE5", alpha=0.52, zorder=0)

    # Distribusi tipis populasi di latar belakang
    bins = np.linspace(x_min, x_max, 36)
    ax.hist(skor_pop, bins=bins, density=True, color="#64748B", alpha=0.18, edgecolor="none", zorder=1)

    # Garis batas -1, 0, +1
    ax.axvline(-1.0, color="#D97706", linestyle="--", linewidth=1.35, zorder=2)
    ax.axvline(0.0, color="#0F172A", linestyle="-", linewidth=2.0, zorder=3)
    ax.axvline(1.0, color="#D97706", linestyle="--", linewidth=1.35, zorder=2)

    y_top = ax.get_ylim()[1]
    y_mid = y_top * 0.48
    y_lbl = y_top * 0.94

    ax.text((x_min - 1.0) / 2, y_lbl, "Tidak Lulus (< -1)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#B91C1C")
    ax.text(0.0, y_lbl, "Margin (-1 s.d. +1)", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#92400E")
    ax.text((x_max + 1.0) / 2, y_lbl, "Lulus (> +1)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#047857")

    # Posisi mahasiswa aktif
    ax.axvline(skor_input, color="#1E3A5F", linestyle=":", linewidth=1.4, zorder=4)
    ax.scatter(
        [skor_input], [y_mid],
        color="#F59E0B", edgecolors="#0F172A", linewidths=1.3,
        marker="*", s=340, zorder=6, label="Posisi Mahasiswa",
    )
    ha_pos = "left" if skor_input < x_max - 1.6 else "right"
    offset = 0.16 if ha_pos == "left" else -0.16
    ax.text(
        skor_input + offset, y_mid,
        f" f(z) = {skor_input:+.2f}",
        ha=ha_pos, va="center", fontsize=8.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        zorder=7,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_yticks([])
    ax.set_xlabel("Skor Keputusan SVM  f(z)  —  Batas 0 (Hyperplane), Garis Putus (-1 / +1)", fontsize=8.6, color="#334155", labelpad=5)
    ax.tick_params(axis="x", labelsize=8.2, colors="#475569")

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.26)
    return fig


def _buat_plot_kontribusi_fitur(bundle: dict, hasil: dict):
    """Opsi A (2): Kontribusi eksak w_i * z_i untuk masing-masing fitur."""
    cols = bundle["feature_cols"]
    labels = [bundle["feature_labels"][c] for c in cols]
    kontribusi = hasil["kontribusi"]

    warna = ["#059669" if v >= 0 else "#DC2626" for v in kontribusi]
    max_abs = max(float(np.max(np.abs(kontribusi))), 1.0)
    lim = max_abs * 1.32

    fig, ax = plt.subplots(figsize=(7.6, 2.7), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y = np.arange(len(labels))
    bars = ax.barh(y, kontribusi, color=warna, height=0.52, edgecolor="none", zorder=3)
    ax.axvline(0.0, color="#0F172A", linewidth=1.25, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Kontribusi ke Skor Keputusan  (wᵢ × zᵢ)  —  Positif mendukung Lulus, Negatif mendukung Tidak Lulus", fontsize=8.2, color="#475569", labelpad=5)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.75, zorder=0)
    ax.tick_params(axis="x", labelsize=8.1, colors="#64748B")
    ax.tick_params(axis="y", length=0)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#E2E8F0")

    for bar, val in zip(bars, kontribusi):
        ha = "left" if val >= 0 else "right"
        offset = lim * 0.025 if val >= 0 else -lim * 0.025
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
        )

    fig.subplots_adjust(left=0.22, right=0.96, top=0.93, bottom=0.24)
    return fig


def render(bundle: dict, preset: dict):
    defaults = {
        "input_uts": 72.0,
        "input_uas": 74.0,
        "input_tugas": 78.0,
        "input_hadir": 80,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    pill_cls = "" if bundle["is_default"] else "upload"
    pill_text = (
        f"Dataset Default &middot; {len(bundle['df']):,} Data"
        if bundle["is_default"]
        else f"Upload: {bundle['source_name']}"
    )

    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">Prediksi Mandiri</h1>
                <p class="page-subtitle">Uji 4 nilai mahasiswa secara real-time dan lihat posisi skor terhadap garis batas SVM linear.</p>
            </div>
            <div class="header-pill {pill_cls}">{pill_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_kiri, col_kanan = st.columns([1.0, 1.45], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Input Data Mahasiswa</div>
                <div class="card-sub">Perubahan angka langsung memperbarui hasil &amp; posisi grafik</div>
                """,
                unsafe_allow_html=True,
            )

            # Grid 2×2
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                nilai_uts = st.number_input(
                    "Nilai UTS", min_value=0.0, max_value=100.0, step=1.0, key="input_uts"
                )
            with r1c2:
                nilai_uas = st.number_input(
                    "Nilai UAS", min_value=0.0, max_value=100.0, step=1.0, key="input_uas"
                )

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                tugas_harian = st.number_input(
                    "Tugas Harian", min_value=0.0, max_value=100.0, step=1.0, key="input_tugas"
                )
            with r2c2:
                persentase_kehadiran = st.number_input(
                    "Persentase kehadiran (%)", min_value=0, max_value=100, step=1, key="input_hadir"
                )

            st.markdown('<div class="scenario-label">Skenario Cepat Demo</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            for col_btn, nama in zip([b1, b2, b3], ["Rajin", "Area Batas", "Berisiko"]):
                sk = preset[nama]
                with col_btn:
                    st.button(
                        nama,
                        key=f"preset_{nama}",
                        on_click=_set_skenario,
                        args=(
                            sk["nilai_uts"],
                            sk["nilai_uas"],
                            sk["tugas_harian"],
                            sk["persentase_kehadiran"],
                        ),
                        width="stretch",
                    )

        hasil = prediksi_satuan(
            bundle["model"], nilai_uts, nilai_uas, tugas_harian, persentase_kehadiran
        )
        is_lulus = hasil["status"] == "Lulus"
        card_cls = "lulus" if is_lulus else "tidak"
        label_besar = "LULUS" if is_lulus else "TIDAK LULUS"
        skor = hasil["skor_margin"]

        if hasil["di_dalam_margin"]:
            margin_cls = "inside"
            margin_text = "Di dalam zona margin &plusmn;1 (area perbatasan, perlu perhatian)"
        elif skor > 1.0:
            margin_cls = "outside"
            margin_text = "Aman di luar margin (f(z) &gt; +1 &middot; zona Lulus kuat)"
        else:
            margin_cls = "outside"
            margin_text = "Di luar margin (f(z) &lt; -1 &middot; zona Tidak Lulus kuat)"

        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <div class="result-top">
                    <span class="result-kicker">Hasil Prediksi SVM</span>
                    <span class="result-badge">f(z) = {skor:+.3f}</span>
                </div>
                <div class="result-status {card_cls}">{label_besar}</div>
                <div class="result-margin-note {margin_cls}">{margin_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        akurasi_pct = bundle["akurasi"] * 100
        sv_total = bundle["sv_total"]
        n_latih = len(bundle["X_train"])
        st.markdown(
            f"""
            <div class="kpi-mini-grid">
                <div class="kpi-mini">
                    <div class="kpi-mini-label">Akurasi Uji</div>
                    <div class="kpi-mini-value">{akurasi_pct:.2f}%</div>
                    <div class="kpi-mini-sub">{bundle['benar']}/{bundle['total_uji']} benar</div>
                </div>
                <div class="kpi-mini">
                    <div class="kpi-mini-label">Support Vectors</div>
                    <div class="kpi-mini-value">{sv_total} / {n_latih:,}</div>
                    <div class="kpi-mini-sub">L: {bundle['sv_lulus']} &middot; TL: {bundle['sv_tidak_lulus']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_kanan:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Skor Keputusan SVM (decision_function)</div>
                <div class="card-sub">Posisi input mahasiswa terhadap garis batas 0, margin -1 s.d. +1, dan distribusi populasi</div>
                """,
                unsafe_allow_html=True,
            )
            fig_skor = _buat_plot_skor_keputusan(bundle, skor)
            st.pyplot(fig_skor, width="stretch")
            plt.close(fig_skor)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Kontribusi Fitur pada Prediksi Ini</div>
                <div class="card-sub">Dihitung eksak dari rumus SVM linear: f(z) = &Sigma;(w&#7522; &times; z&#7522;) + b</div>
                """,
                unsafe_allow_html=True,
            )
            fig_kontr = _buat_plot_kontribusi_fitur(bundle, hasil)
            st.pyplot(fig_kontr, width="stretch")
            plt.close(fig_kontr)

            sum_wz = float(np.sum(hasil["kontribusi"]))
            b_val = hasil["intercept"]
            st.markdown(
                f"""
                <div class="math-box">
                    <strong>Total Kontribusi Fitur (&Sigma; w&#7522;z&#7522;):</strong> {sum_wz:+.4f}
                    &nbsp;|&nbsp;
                    <strong>Bias / Intercept (b):</strong> {b_val:+.4f}
                    &nbsp;|&nbsp;
                    <strong>Skor Total f(z):</strong> {skor:+.4f}
                </div>
                """,
                unsafe_allow_html=True,
            )

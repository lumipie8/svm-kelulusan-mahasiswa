import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap

from svm_model import prediksi_satuan


def _set_skenario(jam: float, hadir: int):
    st.session_state["input_jam"] = float(jam)
    st.session_state["input_hadir"] = int(hadir)


def _buat_plot_svm(bundle: dict, jam_input: float, hadir_input: int):
    model = bundle["model"]
    scaler = model.named_steps["scaler"]
    svm = model.named_steps["svm"]
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]

    fig, ax = plt.subplots(figsize=(7.6, 5.15), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x_min, x_max = 0.0, 20.5
    y_min, y_max = 25.0, 104.0

    # Grid background untuk arsiran zona prediksi
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 260), np.linspace(y_min, y_max, 260))
    grid_df = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=["jam_belajar", "kehadiran"])
    Z = np.where(model.predict(grid_df) == "Lulus", 1, 0).reshape(xx.shape)

    cmap_zona = ListedColormap(["#FEE2E2", "#D1FAE5"])
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], cmap=cmap_zona, alpha=0.38, zorder=0)

    # Garis Hyperplane & Margin ±1 pada skala asli
    w = bundle["w_scaled"]
    b = bundle["b_scaled"]
    x_line = np.linspace(x_min, x_max, 240)
    x_scaled = (x_line - scaler.mean_[0]) / scaler.scale_[0]
    y_hyper = ((0.0 - b - w[0] * x_scaled) / w[1]) * scaler.scale_[1] + scaler.mean_[1]
    y_m1 = ((1.0 - b - w[0] * x_scaled) / w[1]) * scaler.scale_[1] + scaler.mean_[1]
    y_m2 = ((-1.0 - b - w[0] * x_scaled) / w[1]) * scaler.scale_[1] + scaler.mean_[1]

    ax.plot(x_line, y_hyper, color="#0F172A", linewidth=2.0, linestyle="-", label="Hyperplane", zorder=3)
    ax.plot(x_line, y_m1, color="#64748B", linewidth=1.25, linestyle="--", label="Margin (\u00b11)", zorder=2)
    ax.plot(x_line, y_m2, color="#64748B", linewidth=1.25, linestyle="--", zorder=2)

    # Titik data latih
    lulus = X_train[y_train == "Lulus"]
    tidak_lulus = X_train[y_train == "Tidak Lulus"]
    ax.scatter(
        lulus["jam_belajar"], lulus["kehadiran"],
        color="#059669", marker="o", s=58, edgecolors="#FFFFFF", linewidths=0.7,
        label="Lulus (Latih)", zorder=4,
    )
    ax.scatter(
        tidak_lulus["jam_belajar"], tidak_lulus["kehadiran"],
        color="#DC2626", marker="s", s=54, edgecolors="#FFFFFF", linewidths=0.7,
        label="Tidak Lulus (Latih)", zorder=4,
    )

    # Support Vectors dengan bentuk konsisten mengikuti kelasnya (o untuk Lulus, s untuk Tidak Lulus)
    sv_pts = bundle["sv_points"]
    sv_lbl = bundle["sv_labels"]
    sv_lulus = sv_pts[sv_lbl == "Lulus"]
    sv_tidak = sv_pts[sv_lbl == "Tidak Lulus"]

    if len(sv_lulus) > 0:
        ax.scatter(
            sv_lulus[:, 0], sv_lulus[:, 1],
            s=148, facecolors="none", edgecolors="#0F172A", linewidths=1.55,
            marker="o", label="Support Vector", zorder=6,
        )
    if len(sv_tidak) > 0:
        ax.scatter(
            sv_tidak[:, 0], sv_tidak[:, 1],
            s=138, facecolors="none", edgecolors="#0F172A", linewidths=1.55,
            marker="s", zorder=6,
        )

    # Input mahasiswa aktif
    ax.scatter(
        jam_input, hadir_input,
        color="#F59E0B", edgecolors="#0F172A", linewidths=1.2,
        marker="*", s=310, label="Input Mahasiswa", zorder=10,
    )

    # Label halus zona
    ax.text(
        x_max - 0.5, y_max - 2.6, "Zona Lulus",
        ha="right", va="top", fontsize=9.0, fontweight="bold", color="#047857", alpha=0.82,
    )
    ax.text(
        x_min + 0.5, y_min + 2.4, "Zona Tidak Lulus",
        ha="left", va="bottom", fontsize=9.0, fontweight="bold", color="#B91C1C", alpha=0.82,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Jam Belajar per Minggu", fontsize=9.5, color="#334155", labelpad=6)
    ax.set_ylabel("Kehadiran (%)", fontsize=9.5, color="#334155", labelpad=6)
    ax.grid(color="#E2E8F0", linewidth=0.75, alpha=0.9, zorder=1)
    ax.tick_params(labelsize=8.6, colors="#475569")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        handletextpad=0.5,
        columnspacing=1.2,
    )

    fig.subplots_adjust(left=0.09, right=0.975, top=0.86, bottom=0.115)
    return fig


def render(bundle: dict, preset: dict):
    if "input_jam" not in st.session_state:
        st.session_state["input_jam"] = 10.0
    if "input_hadir" not in st.session_state:
        st.session_state["input_hadir"] = 75

    st.markdown(
        """
        <div class="page-header">
            <div>
                <h1 class="page-title">Prediksi Kelulusan Mahasiswa</h1>
                <p class="page-subtitle">Uji input mahasiswa dan lihat posisinya terhadap batas keputusan SVM linear.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_kiri, col_kanan = st.columns([1, 1.48], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Input Data Mahasiswa</div>
                <div class="card-sub">Perubahan angka langsung memperbarui hasil &amp; posisi grafik</div>
                """,
                unsafe_allow_html=True,
            )
            c_in1, c_in2 = st.columns(2)
            with c_in1:
                jam_belajar = st.number_input(
                    "Jam belajar per minggu",
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    key="input_jam",
                )
            with c_in2:
                kehadiran = st.number_input(
                    "Persentase kehadiran (%)",
                    min_value=0,
                    max_value=100,
                    step=1,
                    key="input_hadir",
                )

            st.markdown('<div class="scenario-label">Skenario Cepat Demo</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            for col_btn, nama in zip([b1, b2, b3], ["Rajin", "Area Batas", "Jarang Masuk"]):
                sk = preset[nama]
                with col_btn:
                    st.button(
                        nama,
                        key=f"preset_{nama}",
                        on_click=_set_skenario,
                        args=(sk["jam_belajar"], sk["kehadiran"]),
                        width="stretch",
                    )

        hasil = prediksi_satuan(bundle["model"], jam_belajar, kehadiran)
        is_lulus = hasil["status"] == "Lulus"
        card_cls = "lulus" if is_lulus else "tidak"
        label_besar = "LULUS" if is_lulus else "TIDAK LULUS"

        if hasil["di_dalam_margin"]:
            margin_cls = "inside"
            margin_text = "Di dalam area margin &plusmn;1 (dekat garis batas)"
        else:
            margin_cls = "outside"
            margin_text = "Di luar margin (cukup jauh dari garis batas)"

        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <div class="result-top">
                    <span class="result-kicker">Hasil Prediksi SVM</span>
                    <span class="result-badge">|f(x)| = {hasil['abs_skor']:.2f}</span>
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
                    <div class="kpi-mini-value">{sv_total} / {n_latih}</div>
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
                <div class="card-title">Visualisasi Batas Keputusan SVM Linear (Skala Asli)</div>
                <div class="card-sub">Standarisasi dihitung internal dengan StandardScaler</div>
                """,
                unsafe_allow_html=True,
            )
            fig = _buat_plot_svm(bundle, jam_belajar, kehadiran)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

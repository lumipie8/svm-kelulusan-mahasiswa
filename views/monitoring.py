import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap


def _buat_confusion_matrix(cm: np.ndarray, benar: int, total_uji: int):
    fig, ax = plt.subplots(figsize=(5.1, 4.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    cmap = LinearSegmentedColormap.from_list("navy_light", ["#F1F5F9", "#BFDBFE", "#1E3A5F"])
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(int(cm.max()), 1))

    label_kelas = ["Lulus", "Tidak Lulus"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(label_kelas, fontsize=9.2, color="#0F172A")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(label_kelas, fontsize=9.2, color="#0F172A")
    ax.set_xlabel("Prediksi SVM", fontsize=9.6, fontweight="bold", color="#1E3A5F", labelpad=8)
    ax.set_ylabel("Status Aktual", fontsize=9.6, fontweight="bold", color="#1E3A5F", labelpad=8)

    meleset = total_uji - benar
    threshold = cm.max() * 0.52
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            warna_teks = "#FFFFFF" if val >= threshold else "#0F172A"
            ket = "Tepat" if i == j else "Meleset"
            ax.text(j, i - 0.08, str(val), ha="center", va="center", fontsize=22, fontweight="bold", color=warna_teks)
            ax.text(j, i + 0.22, ket, ha="center", va="center", fontsize=8.4, color=warna_teks, alpha=0.88)

    for spine in ax.spines.values():
        spine.set_edgecolor("#E2E8F0")
        spine.set_linewidth(1.0)

    ax.set_title(
        f"{benar} prediksi tepat · {meleset} meleset dari {total_uji} data uji",
        fontsize=8.8,
        color="#475569",
        pad=10,
    )
    fig.subplots_adjust(left=0.25, right=0.96, top=0.88, bottom=0.18)
    return fig


def render(bundle: dict):
    st.markdown(
        """
        <div class="page-header">
            <div>
                <h1 class="page-title">Monitoring &amp; Evaluasi Data</h1>
                <p class="page-subtitle">Daftar mahasiswa simulasi beserta hasil evaluasi pada 16 data uji.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = bundle["df"].copy()

    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Daftar Monitoring Mahasiswa</div>
            <div class="card-sub">Filter berdasarkan status risiko kelulusan atau pembagian data latih/uji</div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns([1.45, 1.15, 0.8])
        with f1:
            filter_status = st.selectbox(
                "Filter kategori",
                ["Semua", "Tidak Lulus (Perlu Perhatian)", "Area Margin ±1", "Lulus"],
            )
        with f2:
            filter_split = st.selectbox(
                "Pembagian data",
                ["Semua", "Data Latih", "Data Uji"],
            )

        df_tampil = df.copy()
        if filter_status == "Tidak Lulus (Perlu Perhatian)":
            df_tampil = df_tampil[df_tampil["status"] == "Tidak Lulus"]
        elif filter_status == "Area Margin ±1":
            df_tampil = df_tampil[df_tampil["zona_margin"] == "Dalam Margin ±1"]
        elif filter_status == "Lulus":
            df_tampil = df_tampil[df_tampil["status"] == "Lulus"]

        if filter_split == "Data Latih":
            df_tampil = df_tampil[df_tampil["split"] == "Latih"]
        elif filter_split == "Data Uji":
            df_tampil = df_tampil[df_tampil["split"] == "Uji"]

        with f3:
            st.markdown(
                f'<div class="row-count-pill">Menampilkan {len(df_tampil)} / {len(df)} baris</div>',
                unsafe_allow_html=True,
            )

        tabel = df_tampil[["jam_belajar", "kehadiran", "status", "prediksi", "zona_margin", "split"]].rename(
            columns={
                "jam_belajar": "Jam Belajar",
                "kehadiran": "Kehadiran",
                "status": "Status Aktual",
                "prediksi": "Prediksi SVM",
                "zona_margin": "Zona Margin",
                "split": "Split",
            }
        )

        st.dataframe(
            tabel,
            width="stretch",
            hide_index=True,
            height=300,
            column_config={
                "Jam Belajar": st.column_config.NumberColumn("Jam Belajar", format="%.1f jam"),
                "Kehadiran": st.column_config.ProgressColumn(
                    "Kehadiran", min_value=0, max_value=100, format="%d%%"
                ),
            },
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    col_cm, col_konsep = st.columns([1, 1.1], gap="medium")

    with col_cm:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Confusion Matrix (16 Data Uji)</div>
                <div class="card-sub">Perbandingan label aktual terhadap prediksi model pada data uji</div>
                """,
                unsafe_allow_html=True,
            )
            fig_cm = _buat_confusion_matrix(bundle["cm"], bundle["benar"], bundle["total_uji"])
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)

    with col_konsep:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Ringkasan 4 Konsep Utama SVM</div>
                <div class="card-sub">Poin inti yang mudah dijelaskan saat presentasi di depan dosen</div>
                <div class="concept-grid">
                    <div class="concept-item">
                        <div class="concept-title">Hyperplane</div>
                        <p class="concept-desc">Garis batas lurus yang memisahkan mahasiswa diprediksi Lulus dan Tidak Lulus dengan jarak terbaik.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">Margin (&plusmn;1)</div>
                        <p class="concept-desc">Jarak aman di kiri dan kanan hyperplane. Mahasiswa di area ini cenderung dekat dengan garis batas.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">Support Vectors</div>
                        <p class="concept-desc">Titik data latih paling dekat ke hyperplane yang langsung menentukan arah dan posisi garis batas.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">StandardScaler</div>
                        <p class="concept-desc">Menyamakan skala jam belajar (0.5&ndash;20) dan kehadiran (32&ndash;100%) agar fitur persen tidak mendominasi.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

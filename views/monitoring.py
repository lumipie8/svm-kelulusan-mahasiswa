import hashlib
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from svm_model import (
    FEATURE_COLS,
    FEATURE_LABELS,
    buat_template_csv,
    gabungkan_dataset,
    hapus_batch_riwayat,
    info_backup_default,
    muat_riwayat_prediksi,
    parse_csv_upload,
    prediksi_batch,
    pulihkan_dataset_default,
    simpan_dataset_permanen,
    simpan_riwayat_prediksi,
)


def _buat_distribusi_skor(df: pd.DataFrame):
    """Opsi A (Monitoring): Histogram distribusi decision_function per kelas."""
    skor_lulus = df.loc[df["status"] == "Lulus", "skor_margin"].to_numpy()
    skor_tidak = df.loc[df["status"] == "Tidak Lulus", "skor_margin"].to_numpy()

    semua = df["skor_margin"].to_numpy()
    lo = max(float(np.percentile(semua, 0.5)) - 0.5, -9.5)
    hi = min(float(np.percentile(semua, 99.5)) + 0.5, 9.5)
    bins = np.linspace(lo, hi, 32)

    fig, ax = plt.subplots(figsize=(5.8, 3.65), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.hist(skor_tidak, bins=bins, color="#DC2626", alpha=0.52, label="Tidak Lulus", edgecolor="white", linewidth=0.5, zorder=2)
    ax.hist(skor_lulus, bins=bins, color="#059669", alpha=0.52, label="Lulus", edgecolor="white", linewidth=0.5, zorder=2)

    ax.axvline(-1.0, color="#D97706", linestyle="--", linewidth=1.25, label="Margin (±1)", zorder=3)
    ax.axvline(0.0, color="#0F172A", linestyle="-", linewidth=1.8, label="Batas 0", zorder=4)
    ax.axvline(1.0, color="#D97706", linestyle="--", linewidth=1.25, zorder=3)

    ax.set_xlabel("Skor Keputusan  f(z)", fontsize=9.0, color="#334155")
    ax.set_ylabel("Jumlah Mahasiswa", fontsize=9.0, color="#334155")
    ax.grid(axis="y", color="#EEF2F6", linewidth=0.85, zorder=0)
    ax.tick_params(labelsize=8.2, colors="#64748B")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#E2E8F0")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=7.9, columnspacing=0.9)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.86, bottom=0.15)
    return fig


def _buat_grafik_koefisien(bundle: dict):
    """Opsi A (Monitoring): Pengaruh global masing-masing fitur (coef_ terstandarisasi)."""
    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    coefs = bundle["coef"]

    fig, ax = plt.subplots(figsize=(5.4, 3.65), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y = np.arange(len(labels))
    warna = ["#1E3A5F" if v >= 0 else "#DC2626" for v in coefs]
    bars = ax.barh(y, coefs, color=warna, height=0.52, zorder=3)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1, zorder=2)

    max_abs = max(float(np.max(np.abs(coefs))), 1.0)
    lim = max_abs * 1.28
    min_x = 0.0 if np.all(coefs >= 0) else -lim
    ax.set_xlim(min_x, lim)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlabel("Bobot Koefisien Terstandarisasi (coef_)", fontsize=8.8, color="#334155")
    ax.grid(axis="x", color="#EEF2F6", linewidth=0.85, zorder=0)
    ax.tick_params(axis="x", labelsize=8.2, colors="#64748B")
    ax.tick_params(axis="y", length=0)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#E2E8F0")

    for bar, val in zip(bars, coefs):
        ha = "left" if val >= 0 else "right"
        off = max_abs * 0.03 if val >= 0 else -max_abs * 0.03
        ax.text(
            val + off,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_title(f"Intercept (b) = {bundle['intercept']:+.4f}", fontsize=8.6, color="#475569", pad=10)
    fig.subplots_adjust(left=0.31, right=0.95, top=0.88, bottom=0.15)
    return fig


def _buat_confusion_matrix(cm: np.ndarray, benar: int, total_uji: int):
    fig, ax = plt.subplots(figsize=(5.0, 3.65), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    cmap = LinearSegmentedColormap.from_list("navy_light", ["#F1F5F9", "#BFDBFE", "#1E3A5F"])
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(int(cm.max()), 1))

    label_kelas = ["Lulus", "Tidak Lulus"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(label_kelas, fontsize=9.2, color="#0F172A")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(label_kelas, fontsize=9.2, color="#0F172A")
    ax.set_xlabel("Prediksi SVM", fontsize=9.5, fontweight="bold", color="#1E3A5F", labelpad=8)
    ax.set_ylabel("Status Aktual", fontsize=9.5, fontweight="bold", color="#1E3A5F", labelpad=8)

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
        f"{benar} tepat · {meleset} meleset dari {total_uji} data uji",
        fontsize=8.8,
        color="#475569",
        pad=10,
    )
    fig.subplots_adjust(left=0.25, right=0.96, top=0.88, bottom=0.18)
    return fig


def _render_tab_monitoring(bundle: dict):
    df = bundle["df"].copy()
    total_uji = bundle["total_uji"]

    # 4 Metrik Evaluasi Dinamis
    m1, m2, m3, m4 = st.columns(4)
    eval_cards = [
        (m1, "Akurasi Uji", f"{bundle['akurasi']*100:.2f}%", f"{bundle['benar']}/{total_uji} benar", "navy"),
        (m2, "Precision (Lulus)", f"{bundle['precision']*100:.2f}%", "Ketepatan tebakan Lulus", "lulus"),
        (m3, "Recall (Lulus)", f"{bundle['recall']*100:.2f}%", "Cakupan Lulus terdeteksi", "lulus"),
        (m4, "F1-Score (Lulus)", f"{bundle['f1']*100:.2f}%", "Keseimbangan P &amp; R", "navy"),
    ]
    for col, label, val, sub, cls in eval_cards:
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

    # 2 Grafik Opsi A: Distribusi Skor & Koefisien Fitur
    g1, g2 = st.columns([1.15, 1], gap="medium")
    with g1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Distribusi Skor decision_function</div>
                <div class="card-sub">Pemisahan kelas Lulus vs Tidak Lulus pada seluruh dataset aktif</div>
                """,
                unsafe_allow_html=True,
            )
            fig_dist = _buat_distribusi_skor(df)
            st.pyplot(fig_dist, width="stretch")
            plt.close(fig_dist)

    with g2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Bobot Koefisien Model SVM (coef_)</div>
                <div class="card-sub">Pengaruh global tiap fitur dalam skala terstandarisasi</div>
                """,
                unsafe_allow_html=True,
            )
            fig_coef = _buat_grafik_koefisien(bundle)
            st.pyplot(fig_coef, width="stretch")
            plt.close(fig_coef)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Confusion Matrix + Ringkasan 4 Konsep
    c_cm, c_konsep = st.columns([1, 1.15], gap="medium")
    with c_cm:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-title">Confusion Matrix ({total_uji} Data Uji)</div>
                <div class="card-sub">Perbandingan status aktual terhadap prediksi model pada data uji</div>
                """,
                unsafe_allow_html=True,
            )
            fig_cm = _buat_confusion_matrix(bundle["cm"], bundle["benar"], total_uji)
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)

    with c_konsep:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Ringkasan 4 Konsep Utama SVM (4 Fitur)</div>
                <div class="card-sub">Poin inti untuk menjelaskan cara kerja model saat presentasi</div>
                <div class="concept-grid">
                    <div class="concept-item">
                        <div class="concept-title">Hyperplane 4D (f(z) = 0)</div>
                        <p class="concept-desc">Bidang pemisah linear dari kombinasi bobot Nilai UTS, UAS, Tugas Harian, dan Kehadiran.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">Zona Margin (&minus;1 s.d. +1)</div>
                        <p class="concept-desc">Area perbatasan di sekitar skor 0. Mahasiswa di rentang ini dekat garis keputusan dan perlu dipantau.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">Support Vectors</div>
                        <p class="concept-desc">Data latih yang paling dekat dengan bidang batas sehingga menentukan posisi dan arah hyperplane.</p>
                    </div>
                    <div class="concept-item">
                        <div class="concept-title">StandardScaler &amp; Mapping Kelas</div>
                        <p class="concept-desc">Semua fitur disamakan skalanya sebelum masuk SVM, dengan label Tidak Lulus = 0 dan Lulus = 1 agar skor &gt; 0 selalu berarti Lulus.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Tabel Monitoring dengan Filter, Sort & Pagination
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Tabel Monitoring Mahasiswa</div>
            <div class="card-sub">Gunakan filter, pengurutan, dan pagination agar nyaman ditelusuri</div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            filter_split = st.selectbox("Split", ["Semua", "Latih", "Uji"], key="mon_split")
        with f2:
            filter_aktual = st.selectbox("Status Aktual", ["Semua", "Lulus", "Tidak Lulus"], key="mon_aktual")
        with f3:
            filter_pred = st.selectbox("Prediksi SVM", ["Semua", "Lulus", "Tidak Lulus"], key="mon_pred")
        with f4:
            filter_zona = st.selectbox(
                "Zona Margin",
                ["Semua", "Zona Margin (±1)", "Lulus (Di Luar Margin)", "Tidak Lulus (Di Luar Margin)"],
                key="mon_zona",
            )

        s1, s2, s3, s4 = st.columns([1.2, 1.0, 0.9, 1.05])
        with s1:
            urut_berdasarkan = st.selectbox(
                "Urutkan",
                ["Default (urutan CSV)", "Skor Terkecil", "Skor Terbesar", "Kehadiran Terendah", "Nilai UAS Tertinggi"],
                key="mon_sort",
            )
        with s2:
            baris_per_hal = st.selectbox("Baris / halaman", [25, 50, 100], index=0, key="mon_page_size")

        df_f = df.copy()
        if filter_split != "Semua":
            df_f = df_f[df_f["split"] == filter_split]
        if filter_aktual != "Semua":
            df_f = df_f[df_f["status"] == filter_aktual]
        if filter_pred != "Semua":
            df_f = df_f[df_f["prediksi"] == filter_pred]
        if filter_zona != "Semua":
            df_f = df_f[df_f["zona_margin"] == filter_zona]

        if urut_berdasarkan == "Skor Terkecil":
            df_f = df_f.sort_values("skor_margin", ascending=True)
        elif urut_berdasarkan == "Skor Terbesar":
            df_f = df_f.sort_values("skor_margin", ascending=False)
        elif urut_berdasarkan == "Kehadiran Terendah":
            df_f = df_f.sort_values("persentase_kehadiran", ascending=True)
        elif urut_berdasarkan == "Nilai UAS Tertinggi":
            df_f = df_f.sort_values("nilai_uas", ascending=False)

        with s3:
            st.markdown(
                f'<div class="row-count-pill">{len(df_f):,} / {len(df):,} baris</div>',
                unsafe_allow_html=True,
            )

        export_df = df_f[
            FEATURE_COLS + ["status", "prediksi", "skor_margin", "zona_margin", "split"]
        ].rename(columns={"status": "status_aktual", "prediksi": "prediksi_svm", "skor_margin": "skor_keputusan"})
        export_df["skor_keputusan"] = export_df["skor_keputusan"].round(4)

        with s4:
            st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh CSV Monitoring",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_monitoring_svm.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        total_hal = max(1, math.ceil(len(df_f) / baris_per_hal))
        if "mon_page" not in st.session_state or st.session_state["mon_page"] > total_hal:
            st.session_state["mon_page"] = 1
        hal = int(st.session_state["mon_page"])
        mulai = (hal - 1) * baris_per_hal
        akhir = mulai + baris_per_hal
        df_page = df_f.iloc[mulai:akhir]

        tabel = df_page[
            FEATURE_COLS + ["status", "prediksi", "skor_margin", "zona_margin", "split"]
        ].rename(
            columns={
                "nilai_uts": "Nilai UTS",
                "nilai_uas": "Nilai UAS",
                "tugas_harian": "Tugas Harian",
                "persentase_kehadiran": "Kehadiran",
                "status": "Status Aktual",
                "prediksi": "Prediksi SVM",
                "skor_margin": "Skor f(z)",
                "zona_margin": "Zona Margin",
                "split": "Split",
            }
        )

        st.dataframe(
            tabel,
            width="stretch",
            hide_index=True,
            column_config={
                "Nilai UTS": st.column_config.NumberColumn("Nilai UTS", format="%.1f"),
                "Nilai UAS": st.column_config.NumberColumn("Nilai UAS", format="%.1f"),
                "Tugas Harian": st.column_config.NumberColumn("Tugas Harian", format="%.1f"),
                "Kehadiran": st.column_config.ProgressColumn(
                    "Kehadiran", min_value=0, max_value=100, format="%d%%"
                ),
                "Skor f(z)": st.column_config.NumberColumn("Skor f(z)", format="%+.3f"),
            },
        )

        p1, p2, p3 = st.columns([0.8, 1.4, 0.8])
        with p1:
            if st.button("← Sebelumnya", key="mon_prev", disabled=hal <= 1, width="stretch"):
                st.session_state["mon_page"] = hal - 1
                st.rerun()
        with p2:
            st.markdown(
                f'<div class="page-info">Halaman <strong>{hal}</strong> dari <strong>{total_hal}</strong></div>',
                unsafe_allow_html=True,
            )
        with p3:
            if st.button("Berikutnya →", key="mon_next", disabled=hal >= total_hal, width="stretch"):
                st.session_state["mon_page"] = hal + 1
                st.rerun()


def _render_tab_upload(bundle: dict):
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Upload CSV (Dual-Mode: Re-training &amp; Prediksi Massal)</div>
            <div class="card-sub">
                Mendukung koma (<code>,</code>) maupun titik koma (<code>;</code>), encoding UTF-8 / UTF-8-SIG / Latin-1, serta desimal koma (mis. <code>75,5</code>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        t1, t2 = st.columns(2)
        with t1:
            st.download_button(
                "Unduh Template CSV Re-training (dengan status)",
                data=buat_template_csv(include_status=True).encode("utf-8"),
                file_name="template_retraining_kelulusan.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with t2:
            st.download_button(
                "Unduh Template CSV Prediksi Massal (tanpa status)",
                data=buat_template_csv(include_status=False).encode("utf-8"),
                file_name="template_batch_prediksi.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        if st.session_state.get("last_save_summary"):
            s = st.session_state.pop("last_save_summary")
            if s.get("jenis") == "pulihkan":
                st.success(
                    f"**Berhasil Memulihkan `kelulusan.csv` ke Backup Default!**  \n"
                    f"Total data aktif sekarang: **{s['jumlah_akhir']:,} baris** "
                    f"({len(bundle['X_train']):,} latih / {bundle['total_uji']:,} uji)."
                )
            else:
                info_bak = " File cadangan `kelulusan_backup_default.csv` dibuat otomatis." if s.get("backup_dibuat") else ""
                st.success(
                    f"**Tersimpan Permanen ke `data/kelulusan.csv` (`{s['filename']}`)**  \n"
                    f"Baris sebelumnya: **{s['jumlah_sebelum']:,}** · "
                    f"Baris CSV baru: **{s['jumlah_baru']:,}** · "
                    f"Duplikat dilewati: **{s['duplikat_dilewati']:,}** · "
                    f"**Total akhir di `kelulusan.csv`: {s['jumlah_akhir']:,} baris** "
                    f"({len(bundle['X_train']):,} latih / {bundle['total_uji']:,} uji).{info_bak}"
                )

        if st.session_state.get("last_riwayat_msg"):
            msg_r = st.session_state.pop("last_riwayat_msg")
            if msg_r["ok"]:
                st.success(msg_r["text"])
            else:
                st.warning(msg_r["text"])

        ringk_terakhir = st.session_state.get("last_merge_summary")
        if ringk_terakhir:
            if ringk_terakhir["mode"] == "gabung":
                st.info(
                    f"**Perubahan Sesi Sementara (`{ringk_terakhir['filename']}`)**  \n"
                    f"Data sebelum digabung: **{ringk_terakhir['jumlah_sebelum']:,}** · "
                    f"Baris CSV baru: **{ringk_terakhir['jumlah_baru']:,}** · "
                    f"Duplikat dilewati: **{ringk_terakhir['duplikat_dilewati']:,}** · "
                    f"**Total data sesi: {ringk_terakhir['jumlah_akhir']:,} baris** "
                    f"({len(bundle['X_train']):,} latih / {bundle['total_uji']:,} uji). "
                    "Belum tersimpan permanen — klik **Simpan Permanen ke kelulusan.csv** di bawah jika ingin menyimpan."
                )
            else:
                st.info(
                    f"**Dataset Sesi Diganti Sementara (`{ringk_terakhir['filename']}`)**  \n"
                    f"Total data sesi sekarang: **{ringk_terakhir['jumlah_akhir']:,} baris** "
                    f"({len(bundle['X_train']):,} latih / {bundle['total_uji']:,} uji)."
                )

        if not bundle["is_default"]:
            st.markdown("---")
            st.markdown(
                """
                <div class="card-title" style="margin-bottom:4px;">Simpan Perubahan Sesi ke Disk</div>
                <div class="card-sub">
                    Dataset yang sedang aktif masih bersifat sementara di sesi ini. Simpan permanen ke <code>data/kelulusan.csv</code> agar tidak hilang saat refresh/restart.
                </div>
                """,
                unsafe_allow_html=True,
            )
            konfirmasi_sesi = st.checkbox(
                "Saya yakin menyimpan perubahan ini secara permanen ke kelulusan.csv",
                value=False,
                key="chk_confirm_save_sesi",
            )
            if st.button(
                "Simpan Permanen ke kelulusan.csv",
                icon=":material/save:",
                type="primary",
                disabled=not konfirmasi_sesi,
                key="btn_save_sesi_permanent",
            ):
                try:
                    info_s = simpan_dataset_permanen(bundle["df"])
                    r_meta = st.session_state.get("last_merge_summary") or {}
                    st.session_state["last_save_summary"] = {
                        "jenis": "simpan",
                        "filename": r_meta.get("filename", bundle["source_name"]),
                        "jumlah_sebelum": r_meta.get("jumlah_sebelum", len(bundle["df"])),
                        "jumlah_baru": r_meta.get("jumlah_baru", len(bundle["df"])),
                        "duplikat_dilewati": r_meta.get("duplikat_dilewati", 0),
                        "jumlah_akhir": info_s["jumlah_baris"],
                        "backup_dibuat": info_s["backup_dibuat"],
                    }
                    st.session_state["active_upload"] = None
                    st.session_state["applied_upload_hashes"] = set()
                    st.session_state["last_merge_summary"] = None
                    st.session_state["mon_page"] = 1
                    st.cache_resource.clear()
                    st.rerun()
                except PermissionError as exc:
                    st.error(str(exc))

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Pilih file CSV mahasiswa",
            type=["csv"],
            help="Jika kolom `status` tersedia → Mode Re-training. Jika tidak ada → Mode Prediksi Massal.",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            file_hash = hashlib.md5(raw_bytes).hexdigest()
            parsed = parse_csv_upload(raw_bytes, uploaded.name)

            if not parsed["ok"]:
                st.error(parsed["error"])
                return

            lap = parsed["laporan"]
            alasan = lap["alasan_lewat"]
            info_mode = "Mode A — Re-training (kolom `status` terdeteksi)" if parsed["mode"] == "retrain" else "Mode B — Prediksi Massal (tanpa kolom `status`)"
            st.info(
                f"**{info_mode}**  \n"
                f"Encoding: `{lap['encoding']}` · Pemisah: `{lap['delimiter']}` · "
                f"Baris valid: **{lap['total_valid']}** dari {lap['total_awal']} · "
                f"Dilewati: **{lap['baris_dilewati']}** "
                f"(kosong/non-angka: {alasan['kosong_atau_non_angka']}, "
                f"luar 0–100: {alasan['luar_rentang']}, label invalid: {alasan['label_invalid']}) · "
                f"Angka desimal koma diperbaiki: **{lap['angka_diperbaiki']}**"
            )

            if parsed["mode"] == "retrain":
                st.markdown("#### Opsi Penerapan Re-training")
                mode_terap = st.radio(
                    "Pilih cara menerapkan data baru ke model",
                    ["Gabungkan (Tambah ke Data Aktif)", "Ganti Dataset Sesi"],
                    index=0,
                    horizontal=True,
                    key="radio_mode_retrain",
                )

                lewati_dup = True
                if mode_terap == "Gabungkan (Tambah ke Data Aktif)":
                    lewati_dup = st.checkbox(
                        "Lewati baris duplikat (cek kesamaan seluruh 5 kolom)",
                        value=True,
                        key="chk_skip_dup",
                    )

                applied_hashes = st.session_state.setdefault("applied_upload_hashes", set())
                sudah_diterapkan = file_hash in applied_hashes
                izinkan_ulang = False

                if sudah_diterapkan:
                    st.warning(
                        f"File **{uploaded.name}** sudah pernah diterapkan pada sesi ini. "
                        "Untuk mencegah penggabungan ganda, centang konfirmasi di bawah jika memang ingin menerapkannya ulang, "
                        "atau reset ke dataset default."
                    )
                    izinkan_ulang = st.checkbox(
                        "Izinkan terapkan ulang file yang sama",
                        value=False,
                        key=f"chk_reapply_{file_hash}",
                    )

                konfirmasi_file_perm = st.checkbox(
                    "Saya yakin menyimpan perubahan ini secara permanen ke kelulusan.csv",
                    value=False,
                    key=f"chk_confirm_file_{file_hash}",
                )

                act1, act2 = st.columns(2)
                with act1:
                    klik_sesi = st.button(
                        "Terapkan ke Sesi",
                        icon=":material/model_training:",
                        disabled=sudah_diterapkan and not izinkan_ulang,
                        key="btn_apply_retrain",
                        width="stretch",
                    )
                with act2:
                    klik_perm = st.button(
                        "Simpan Permanen ke kelulusan.csv",
                        type="primary",
                        icon=":material/save:",
                        disabled=(not konfirmasi_file_perm) or (sudah_diterapkan and not izinkan_ulang),
                        key="btn_save_direct_permanent",
                        width="stretch",
                    )

                if klik_sesi:
                    if mode_terap == "Gabungkan (Tambah ke Data Aktif)":
                        df_gabung, ringk_gabung = gabungkan_dataset(
                            bundle["df"], parsed["df"], lewati_duplikat=lewati_dup
                        )
                        combined_hash = hashlib.md5(
                            df_gabung.to_csv(index=False).encode("utf-8")
                        ).hexdigest()
                        ditambahkan = ringk_gabung["jumlah_akhir"] - ringk_gabung["jumlah_sebelum"]
                        st.session_state["active_upload"] = {
                            "hash": combined_hash,
                            "filename": f"Gabungan (+{ditambahkan:,} data · {uploaded.name})",
                            "df": df_gabung,
                        }
                        st.session_state["last_merge_summary"] = {
                            "mode": "gabung",
                            "filename": uploaded.name,
                            **ringk_gabung,
                        }
                    else:
                        st.session_state["active_upload"] = {
                            "hash": file_hash,
                            "filename": uploaded.name,
                            "df": parsed["df"][FEATURE_COLS + ["status"]].copy(),
                        }
                        st.session_state["last_merge_summary"] = {
                            "mode": "ganti",
                            "filename": uploaded.name,
                            "jumlah_sebelum": len(bundle["df"]),
                            "jumlah_baru": len(parsed["df"]),
                            "duplikat_dilewati": 0,
                            "jumlah_akhir": len(parsed["df"]),
                        }
                    applied_hashes.add(file_hash)
                    st.session_state["mon_page"] = 1
                    st.rerun()

                if klik_perm:
                    try:
                        if mode_terap == "Gabungkan (Tambah ke Data Aktif)":
                            df_target, ringk_target = gabungkan_dataset(
                                bundle["df"], parsed["df"], lewati_duplikat=lewati_dup
                            )
                        else:
                            df_target = parsed["df"][FEATURE_COLS + ["status"]].copy()
                            ringk_target = {
                                "jumlah_sebelum": len(bundle["df"]),
                                "jumlah_baru": len(df_target),
                                "duplikat_dilewati": 0,
                                "jumlah_akhir": len(df_target),
                            }
                        info_s = simpan_dataset_permanen(df_target)
                        st.session_state["last_save_summary"] = {
                            "jenis": "simpan",
                            "filename": uploaded.name,
                            **ringk_target,
                            "backup_dibuat": info_s["backup_dibuat"],
                        }
                        applied_hashes.add(file_hash)
                        st.session_state["active_upload"] = None
                        st.session_state["last_merge_summary"] = None
                        st.session_state["mon_page"] = 1
                        st.cache_resource.clear()
                        st.rerun()
                    except PermissionError as exc:
                        st.error(str(exc))

                st.dataframe(parsed["df"].head(15), width="stretch", hide_index=True)
            else:
                hasil_df, ringk = prediksi_batch(bundle["model"], parsed["df"])
                b1, b2, b3, b4 = st.columns(4)
                for col, lbl, val, cls in [
                    (b1, "Total Diprediksi", f"{ringk['total']:,}", "navy"),
                    (b2, "Prediksi Lulus", f"{ringk['lulus']:,}", "lulus"),
                    (b3, "Tidak Lulus", f"{ringk['tidak_lulus']:,}", "tidak"),
                    (b4, "Zona Margin (±1)", f"{ringk['zona_margin']:,}", "warn"),
                ]:
                    with col:
                        st.markdown(
                            f"""
                            <div class="kpi-card">
                                <div class="kpi-label">{lbl}</div>
                                <div class="kpi-value {cls}">{val}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

                ba1, ba2 = st.columns(2)
                with ba1:
                    st.download_button(
                        "Unduh Hasil Prediksi Massal (CSV)",
                        data=hasil_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"hasil_prediksi_{uploaded.name}",
                        mime="text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )
                with ba2:
                    if st.button(
                        "Simpan Permanen ke Riwayat Prediksi",
                        type="primary",
                        icon=":material/history:",
                        key=f"btn_save_riwayat_{file_hash}",
                        width="stretch",
                    ):
                        try:
                            res_r = simpan_riwayat_prediksi(hasil_df, uploaded.name, file_hash)
                            if res_r["saved"]:
                                st.session_state["last_riwayat_msg"] = {
                                    "ok": True,
                                    "text": (
                                        f"Berhasil menyimpan **{res_r['jumlah_baris']:,} baris** "
                                        f"(Batch `{res_r['id_batch']}` dari `{uploaded.name}`) "
                                        f"ke `data/riwayat_prediksi.csv`. Total riwayat: **{res_r['total_riwayat']:,} baris**. "
                                        "File `kelulusan.csv` tidak diubah."
                                    ),
                                }
                            else:
                                st.session_state["last_riwayat_msg"] = {
                                    "ok": False,
                                    "text": res_r["message"],
                                }
                            st.rerun()
                        except PermissionError as exc:
                            st.error(str(exc))

                with st.expander("Catatan Keamanan: Mengapa hasil Mode B tidak masuk ke kelulusan.csv?"):
                    st.markdown(
                        "Kolom `prediksi_svm` adalah **hasil tebakan model**, bukan label aktual. "
                        "Mencampurnya langsung ke `kelulusan.csv` dapat menimbulkan bias *pseudo-labeling / self-training*. "
                        "Jika memang dibutuhkan untuk simulasi data latih baru, ekspor hasil CSV ini, "
                        "verifikasi/koreksi kolom `status` secara manual di Microsoft Excel, lalu unggah kembali lewat **Mode A (Re-training)**."
                    )

                st.dataframe(
                    hasil_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "nilai_uts": st.column_config.NumberColumn("Nilai UTS", format="%.1f"),
                        "nilai_uas": st.column_config.NumberColumn("Nilai UAS", format="%.1f"),
                        "tugas_harian": st.column_config.NumberColumn("Tugas Harian", format="%.1f"),
                        "persentase_kehadiran": st.column_config.ProgressColumn(
                            "Kehadiran", min_value=0, max_value=100, format="%d%%"
                        ),
                        "skor_keputusan": st.column_config.NumberColumn("Skor f(z)", format="%+.4f"),
                    },
                )


def _render_tab_riwayat():
    riwayat = muat_riwayat_prediksi()
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Riwayat Prediksi Tersimpan (<code>data/riwayat_prediksi.csv</code>)</div>
            <div class="card-sub">Hasil Prediksi Massal (Mode B) disimpan terpisah di disk agar tidak mencemari data latih <code>kelulusan.csv</code>.</div>
            """,
            unsafe_allow_html=True,
        )

        if riwayat.empty:
            st.info(
                "Belum ada batch prediksi massal yang disimpan. "
                "Unggah CSV tanpa kolom `status` di tab **Upload CSV (Re-training / Batch)**, "
                "lalu klik **Simpan Permanen ke Riwayat Prediksi**."
            )
            return

        # Ringkasan per batch
        ringk_batch = (
            riwayat.groupby(["id_batch", "waktu_upload", "nama_file"], as_index=False)
            .agg(
                jumlah_baris=("prediksi_svm", "size"),
                lulus=("prediksi_svm", lambda s: int((s == "Lulus").sum())),
                tidak_lulus=("prediksi_svm", lambda s: int((s == "Tidak Lulus").sum())),
                zona_margin=("zona_margin", lambda s: int((s == "Zona Margin (±1)").sum())),
            )
            .sort_values("waktu_upload", ascending=False)
        )
        st.markdown("#### Daftar Batch Tersimpan")
        st.dataframe(
            ringk_batch.rename(
                columns={
                    "id_batch": "ID Batch",
                    "waktu_upload": "Waktu Upload",
                    "nama_file": "Nama File",
                    "jumlah_baris": "Jumlah Baris",
                    "lulus": "Lulus",
                    "tidak_lulus": "Tidak Lulus",
                    "zona_margin": "Zona Margin (±1)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        # Filter & pencarian
        st.markdown("#### Pratinjau Data Riwayat")
        pilihan_batch = ["Semua Batch"] + [
            f"{r['id_batch']} — {r['nama_file']}" for _, r in ringk_batch.iterrows()
        ]
        rf1, rf2, rf3 = st.columns([1.4, 1.1, 0.9])
        with rf1:
            batch_terpilih = st.selectbox("Filter batch", pilihan_batch, key="riwayat_filter_batch")
        with rf2:
            kata_cari = st.text_input("Cari nama file / prediksi", "", key="riwayat_search")

        df_r = riwayat.copy()
        id_batch_aktif = None
        if batch_terpilih != "Semua Batch":
            id_batch_aktif = batch_terpilih.split(" — ", 1)[0]
            df_r = df_r[df_r["id_batch"].astype(str) == id_batch_aktif]

        if kata_cari.strip():
            q = kata_cari.strip().lower()
            mask = (
                df_r["nama_file"].astype(str).str.lower().str.contains(q, na=False)
                | df_r["prediksi_svm"].astype(str).str.lower().str.contains(q, na=False)
                | df_r["zona_margin"].astype(str).str.lower().str.contains(q, na=False)
            )
            df_r = df_r[mask]

        with rf3:
            st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh Riwayat (CSV)",
                data=df_r.to_csv(index=False).encode("utf-8"),
                file_name="riwayat_prediksi_export.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        st.caption(f"Menampilkan **{len(df_r):,}** dari **{len(riwayat):,}** total baris riwayat (pratinjau hingga 200 baris pertama).")
        st.dataframe(
            df_r.head(200)[
                [
                    "id_batch",
                    "waktu_upload",
                    "nama_file",
                    "nilai_uts",
                    "nilai_uas",
                    "tugas_harian",
                    "persentase_kehadiran",
                    "prediksi_svm",
                    "skor_keputusan",
                    "zona_margin",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "nilai_uts": st.column_config.NumberColumn("Nilai UTS", format="%.1f"),
                "nilai_uas": st.column_config.NumberColumn("Nilai UAS", format="%.1f"),
                "tugas_harian": st.column_config.NumberColumn("Tugas Harian", format="%.1f"),
                "persentase_kehadiran": st.column_config.ProgressColumn(
                    "Kehadiran", min_value=0, max_value=100, format="%d%%"
                ),
                "skor_keputusan": st.column_config.NumberColumn("Skor f(z)", format="%+.4f"),
            },
        )

        # Hapus batch terpilih dengan konfirmasi
        st.markdown("---")
        batch_hapus = st.selectbox(
            "Pilih batch yang ingin dihapus",
            [f"{r['id_batch']} — {r['nama_file']} ({r['jumlah_baris']} baris)" for _, r in ringk_batch.iterrows()],
            key="riwayat_del_select",
        )
        id_hapus = batch_hapus.split(" — ", 1)[0]
        konfirmasi_hapus = st.checkbox(
            f"Saya yakin ingin menghapus permanen batch {id_hapus} dari riwayat_prediksi.csv",
            value=False,
            key="chk_confirm_del_batch",
        )
        if st.button(
            "Hapus Batch Terpilih",
            icon=":material/delete:",
            disabled=not konfirmasi_hapus,
            key="btn_delete_batch",
        ):
            try:
                res_del = hapus_batch_riwayat(id_hapus)
                st.session_state["last_riwayat_msg"] = {
                    "ok": True,
                    "text": f"Batch `{id_hapus}` berhasil dihapus ({res_del['deleted']} baris). Sisa riwayat: **{res_del['total_sisa']:,} baris**.",
                }
                st.rerun()
            except PermissionError as exc:
                st.error(str(exc))


def render(bundle: dict):
    total_uji = bundle["total_uji"]
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">Monitoring &amp; Evaluasi Data</h1>
                <p class="page-subtitle">Evaluasi model SVM pada {total_uji:,} data uji, penelusuran tabel, serta fitur Upload CSV dual-mode.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Indikator dataset aktif + tombol Refresh, Batalkan Sesi, & Pulihkan Backup
    banner_cls = "" if bundle["is_default"] else "upload"
    status_teks = (
        f"<strong>Tersimpan Permanen di kelulusan.csv</strong> &middot; {len(bundle['df']):,} data ({len(bundle['X_train']):,} latih / {total_uji:,} uji)"
        if bundle["is_default"]
        else f"<strong>Upload Sesi (Sementara):</strong> {bundle['source_name']} ({len(bundle['df']):,} data &middot; {len(bundle['X_train']):,} latih / {total_uji:,} uji)"
    )

    if bundle["is_default"]:
        bc1, bc2 = st.columns([4.0, 1.0])
        with bc1:
            st.markdown(f'<div class="dataset-banner {banner_cls}">{status_teks}</div>', unsafe_allow_html=True)
        with bc2:
            if st.button("Refresh Data", key="btn_refresh_csv", icon=":material/refresh:", width="stretch"):
                st.cache_resource.clear()
                st.rerun()
    else:
        bc1, bc2, bc3 = st.columns([3.0, 1.0, 1.55])
        with bc1:
            st.markdown(f'<div class="dataset-banner {banner_cls}">{status_teks}</div>', unsafe_allow_html=True)
        with bc2:
            if st.button("Refresh Data", key="btn_refresh_csv", icon=":material/refresh:", width="stretch"):
                st.cache_resource.clear()
                st.rerun()
        with bc3:
            if st.button(
                "Batalkan Perubahan Sesi",
                key="btn_reset_default",
                icon=":material/restore:",
                width="stretch",
            ):
                st.session_state["active_upload"] = None
                st.session_state["applied_upload_hashes"] = set()
                st.session_state["last_merge_summary"] = None
                st.session_state["mon_page"] = 1
                st.rerun()

    bak_info = info_backup_default()
    if bak_info["ada"] and bundle["is_default"] and len(bundle["df"]) != bak_info["jumlah_baris"]:
        with st.expander(f"Pulihkan kelulusan.csv ke Default ({bak_info['jumlah_baris']:,} data)"):
            st.caption(
                f"File cadangan `data/kelulusan_backup_default.csv` tersedia ({bak_info['jumlah_baris']:,} baris). "
                "Pemulihan akan menimpa isi `data/kelulusan.csv` saat ini dengan kondisi awal."
            )
            konf_pulih = st.checkbox(
                f"Saya yakin memulihkan kelulusan.csv ke backup default ({bak_info['jumlah_baris']:,} data)",
                value=False,
                key="chk_confirm_restore",
            )
            if st.button(
                f"Pulihkan kelulusan.csv ke Default ({bak_info['jumlah_baris']:,} data)",
                icon=":material/restore_page:",
                disabled=not konf_pulih,
                key="btn_restore_backup",
            ):
                try:
                    info_p = pulihkan_dataset_default()
                    st.session_state["last_save_summary"] = {
                        "jenis": "pulihkan",
                        "jumlah_akhir": info_p["jumlah_baris"],
                    }
                    st.session_state["active_upload"] = None
                    st.session_state["applied_upload_hashes"] = set()
                    st.session_state["last_merge_summary"] = None
                    st.session_state["mon_page"] = 1
                    st.cache_resource.clear()
                    st.rerun()
                except (PermissionError, FileNotFoundError) as exc:
                    st.error(str(exc))

    tab_mon, tab_up, tab_riw = st.tabs([
        "Monitoring & Evaluasi",
        "Upload CSV (Re-training / Batch)",
        "Riwayat Prediksi Tersimpan",
    ])
    with tab_mon:
        _render_tab_monitoring(bundle)
    with tab_up:
        _render_tab_upload(bundle)
    with tab_riw:
        _render_tab_riwayat()

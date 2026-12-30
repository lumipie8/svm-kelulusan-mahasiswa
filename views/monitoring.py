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
    atur_dataset_aktif,
    buat_template_csv,
    hapus_baris_dataset,
    hapus_dataset_upload,
    info_backup_default,
    muat_registry,
    parse_csv_upload,
    pulihkan_dataset_default,
    tambah_dataset_upload,
)


def _buat_distribusi_skor(df: pd.DataFrame):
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

        # Hapus baris data tertentu (khusus saat mode "Gunakan 1 Dataset Saja")
        if bundle["active_mode"] == "single" and bundle["active_id"]:
            with st.expander("Hapus Salah Satu Baris Data"):
                st.caption(
                    f"Menghapus baris secara permanen dari **`{bundle['source_name']}`**. "
                    "Jika file yang diubah adalah `kelulusan.csv`, backup `kelulusan_backup_default.csv` tetap utuh."
                )
                opsi_baris = [
                    f"#{idx + 1} — UTS: {r['nilai_uts']:.1f} | UAS: {r['nilai_uas']:.1f} | "
                    f"Tugas: {r['tugas_harian']:.1f} | Hadir: {int(r['persentase_kehadiran'])}% | {r['status']}"
                    for idx, r in df.iterrows()
                ]
                pilih_hapus = st.multiselect(
                    "Pilih 1 atau beberapa baris yang ingin dihapus",
                    options=list(range(len(opsi_baris))),
                    format_func=lambda i: opsi_baris[i],
                    key="del_rows_select",
                )
                if pilih_hapus:
                    konf_hapus_baris = st.checkbox(
                        f"Saya yakin menghapus permanen {len(pilih_hapus)} baris terpilih dari {bundle['source_name']}",
                        value=False,
                        key="chk_confirm_del_rows",
                    )
                    if st.button(
                        "Hapus Baris Terpilih",
                        icon=":material/delete:",
                        disabled=not konf_hapus_baris,
                        key="btn_del_rows",
                    ):
                        try:
                            res_d = hapus_baris_dataset(bundle["active_id"], pilih_hapus)
                            if res_d["ok"]:
                                st.session_state["mon_flash"] = {
                                    "ok": True,
                                    "text": (
                                        f"Berhasil menghapus **{res_d['dihapus']} baris** dari `{res_d['nama_file']}`. "
                                        f"Sisa data: **{res_d['sisa']:,} baris**."
                                    ),
                                }
                                st.session_state["mon_page"] = 1
                                st.cache_resource.clear()
                                st.rerun()
                            else:
                                st.error(res_d["error"])
                        except PermissionError as exc:
                            st.error(str(exc))


def _render_tab_kelola(bundle: dict):
    if st.session_state.get("mon_flash"):
        msg = st.session_state.pop("mon_flash")
        if msg["ok"]:
            st.success(msg["text"])
        else:
            st.warning(msg["text"])

    # Panel 1: Upload CSV (Wajib dengan Kolom status)
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Upload CSV (Wajib dengan Kolom <code>status</code>)</div>
            <div class="card-sub">
                Mendukung koma (<code>,</code>) maupun titik koma (<code>;</code>), encoding UTF-8 / UTF-8-SIG / Latin-1, serta desimal koma (mis. <code>75,5</code>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.download_button(
            "Unduh Template CSV Re-training (dengan status)",
            data=buat_template_csv().encode("utf-8"),
            file_name="template_retraining_kelulusan.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Pilih file CSV dataset berlabel (wajib kolom `status`)",
            type=["csv"],
            key="uploader_retrain",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            raw_hash = hashlib.md5(raw_bytes).hexdigest()
            parsed = parse_csv_upload(raw_bytes, uploaded.name)

            if not parsed["ok"]:
                st.error(parsed["error"])
            else:
                lap = parsed["laporan"]
                alasan = lap["alasan_lewat"]
                st.info(
                    f"**File Valid (`{uploaded.name}`)**  \n"
                    f"Encoding: `{lap['encoding']}` · Pemisah: `{lap['delimiter']}` · "
                    f"Baris valid: **{lap['total_valid']:,}** dari {lap['total_awal']:,} · "
                    f"Dilewati: **{lap['baris_dilewati']:,}** "
                    f"(kosong/non-angka: {alasan['kosong_atau_non_angka']}, "
                    f"luar 0–100: {alasan['luar_rentang']}, label invalid: {alasan['label_invalid']}) · "
                    f"Desimal koma diperbaiki: **{lap['angka_diperbaiki']:,}**"
                )

                aktifkan_langsung = st.radio(
                    "Setelah file disimpan",
                    ["Langsung aktifkan dataset ini saja", "Tetap gunakan dataset aktif saat ini"],
                    index=0,
                    horizontal=True,
                    key=f"radio_after_save_{raw_hash}",
                )

                if st.button(
                    "Simpan File ke Daftar Dataset",
                    type="primary",
                    icon=":material/save:",
                    key=f"btn_save_file_{raw_hash}",
                ):
                    try:
                        res = tambah_dataset_upload(
                            parsed["df"],
                            uploaded.name,
                            raw_hash,
                            aktifkan=(aktifkan_langsung == "Langsung aktifkan dataset ini saja"),
                        )
                        if res["saved"]:
                            e = res["entry"]
                            st.session_state["mon_flash"] = {
                                "ok": True,
                                "text": (
                                    f"File **`{e['nama_file']}`** berhasil disimpan ke `uploaded_datasets/` "
                                    f"(**{e['jumlah_baris']:,} baris** · Lulus: {e['jumlah_lulus']:,} / "
                                    f"Tidak Lulus: {e['jumlah_tidak_lulus']:,})."
                                ),
                            }
                            st.session_state["mon_page"] = 1
                            st.cache_resource.clear()
                            st.rerun()
                        else:
                            st.warning(res["message"])
                    except PermissionError as exc:
                        st.error(str(exc))

                st.dataframe(parsed["df"].head(12), width="stretch", hide_index=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Panel 2: Pilih & Kelola Dataset Tersimpan
    reg = muat_registry()
    datasets = reg["datasets"]
    aktif_set = set(reg["active_selection"])

    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Pilih &amp; Kelola Dataset Tersimpan</div>
            <div class="card-sub">
                Pilih satu dataset saja atau gabungkan beberapa file. Pilihan terakhir tersimpan permanen di <code>dataset_registry.json</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Daftar seluruh file tersimpan
        baris_daftar = []
        for d in datasets:
            status_badge = []
            if d["id"] in aktif_set:
                status_badge.append("Aktif")
            if d.get("is_default"):
                status_badge.append("Default")
            baris_daftar.append({
                "Nama File": d["nama_file"],
                "Waktu Upload": d["waktu_upload"],
                "Jumlah Baris": d["jumlah_baris"],
                "Lulus": d["jumlah_lulus"],
                "Tidak Lulus": d["jumlah_tidak_lulus"],
                "Status": " · ".join(status_badge) if status_badge else "Tersimpan",
            })
        st.dataframe(pd.DataFrame(baris_daftar), width="stretch", hide_index=True)

        # Pilihan mode sumber data aktif
        st.markdown("#### Mode Sumber Data Aktif")
        mode_opsi = ["Gunakan 1 Dataset Saja", "Gabungkan Dataset Terpilih"]
        idx_mode = 0 if reg["active_mode"] == "single" else 1
        mode_ui = st.radio(
            "Sumber data pelatihan SVM",
            mode_opsi,
            index=idx_mode,
            horizontal=True,
            key="reg_mode_radio",
        )

        by_id = {d["id"]: d for d in datasets}
        all_ids = [d["id"] for d in datasets]

        if mode_ui == "Gunakan 1 Dataset Saja":
            cur_single = reg["active_selection"][0] if reg["active_selection"] else "default"
            idx_single = all_ids.index(cur_single) if cur_single in all_ids else 0
            pilih_id = st.selectbox(
                "Pilih dataset aktif",
                options=all_ids,
                index=idx_single,
                format_func=lambda i: (
                    f"{by_id[i]['nama_tampilan']}"
                    if by_id[i].get("is_default")
                    else f"{by_id[i]['nama_file']} ({by_id[i]['jumlah_baris']:,} data)"
                ),
                key="reg_single_select",
            )
            if st.button(
                "Terapkan Pilihan Dataset",
                type="primary",
                icon=":material/check_circle:",
                key="btn_apply_single",
            ):
                atur_dataset_aktif("single", [pilih_id], skip_duplicates=True)
                st.session_state["mon_flash"] = {
                    "ok": True,
                    "text": f"Dataset aktif diubah ke **`{by_id[pilih_id]['nama_file']}`** ({by_id[pilih_id]['jumlah_baris']:,} data).",
                }
                st.session_state["mon_page"] = 1
                st.cache_resource.clear()
                st.rerun()
        else:
            default_multi = reg["active_selection"] if len(reg["active_selection"]) >= 2 else all_ids[:2]
            pilih_ids = st.multiselect(
                "Pilih 2 atau lebih dataset untuk digabungkan",
                options=all_ids,
                default=[i for i in default_multi if i in all_ids],
                format_func=lambda i: f"{by_id[i]['nama_file']} ({by_id[i]['jumlah_baris']:,} data)",
                key="reg_multi_select",
            )
            lewati_dup = st.checkbox(
                "Lewati baris duplikat saat menggabungkan",
                value=bool(reg.get("skip_duplicates", True)),
                key="reg_skip_dup",
            )
            if st.button(
                "Terapkan Pilihan Dataset",
                type="primary",
                icon=":material/merge:",
                disabled=len(pilih_ids) < 2,
                key="btn_apply_merge",
            ):
                atur_dataset_aktif("merge", pilih_ids, skip_duplicates=lewati_dup)
                st.session_state["mon_flash"] = {
                    "ok": True,
                    "text": f"Berhasil mengaktifkan gabungan **{len(pilih_ids)} file dataset**.",
                }
                st.session_state["mon_page"] = 1
                st.cache_resource.clear()
                st.rerun()
            if len(pilih_ids) < 2:
                st.caption("Pilih minimal 2 file dataset untuk menggunakan mode gabungan.")

        # Hapus File Dataset (hanya is_default: false)
        upload_only = [d for d in datasets if not d.get("is_default")]
        st.markdown("---")
        st.markdown("#### Hapus File Dataset Tersimpan")
        if not upload_only:
            st.caption("Belum ada file upload tambahan. Dataset default (`kelulusan.csv`) dilindungi dan tidak dapat dihapus.")
        else:
            del_ids = [d["id"] for d in upload_only]
            pilih_del = st.selectbox(
                "Pilih file upload yang akan dihapus",
                options=del_ids,
                format_func=lambda i: f"{by_id[i]['nama_file']} ({by_id[i]['jumlah_baris']:,} data)",
                key="reg_del_file_select",
            )
            konf_del = st.checkbox(
                f"Saya yakin menghapus file {by_id[pilih_del]['nama_file']} secara permanen",
                value=False,
                key=f"chk_del_file_{pilih_del}",
            )
            if st.button(
                "Hapus File Terpilih",
                icon=":material/delete:",
                disabled=not konf_del,
                key="btn_del_file",
            ):
                try:
                    res_del = hapus_dataset_upload(pilih_del)
                    if res_del["deleted"]:
                        tambahan = (
                            " Dataset aktif otomatis dikembalikan ke **Dataset Default (`kelulusan.csv`)**."
                            if res_del["dialihkan_ke_default"]
                            else ""
                        )
                        st.session_state["mon_flash"] = {
                            "ok": True,
                            "text": f"File **`{res_del['nama_file']}`** telah dihapus permanen.{tambahan}",
                        }
                        st.session_state["mon_page"] = 1
                        st.cache_resource.clear()
                        st.rerun()
                    else:
                        st.error(res_del["message"])
                except PermissionError as exc:
                    st.error(str(exc))

        # Pulihkan Default dari Backup (jika backup tersedia & kelulusan.csv berbeda)
        bak = info_backup_default()
        def_entry = by_id.get("default")
        if bak["ada"] and def_entry and def_entry["jumlah_baris"] != bak["jumlah_baris"]:
            st.markdown("---")
            st.markdown("#### Pulihkan Dataset Default dari Backup")
            st.caption(
                f"Backup `data/kelulusan_backup_default.csv` tersedia ({bak['jumlah_baris']:,} baris), "
                f"sedangkan `kelulusan.csv` saat ini berisi {def_entry['jumlah_baris']:,} baris."
            )
            konf_bak = st.checkbox(
                f"Saya yakin memulihkan kelulusan.csv ke backup default ({bak['jumlah_baris']:,} baris)",
                value=False,
                key="chk_restore_default_bak",
            )
            if st.button(
                "Pulihkan Default dari Backup",
                icon=":material/restore_page:",
                disabled=not konf_bak,
                key="btn_restore_default_bak",
            ):
                try:
                    res_p = pulihkan_dataset_default()
                    st.session_state["mon_flash"] = {
                        "ok": True,
                        "text": f"`kelulusan.csv` berhasil dipulihkan ke backup default (**{res_p['jumlah_baris']:,} baris**).",
                    }
                    st.cache_resource.clear()
                    st.rerun()
                except (PermissionError, FileNotFoundError) as exc:
                    st.error(str(exc))


def render(bundle: dict):
    total_uji = bundle["total_uji"]
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">Monitoring &amp; Evaluasi Data</h1>
                <p class="page-subtitle">Evaluasi model SVM pada {total_uji:,} data uji, penelusuran tabel, serta Upload &amp; Kelola CSV Re-training.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    banner_cls = "" if bundle["is_default"] else "upload"
    info_dup = (
        f" &middot; {bundle['duplikat_dilewati']:,} duplikat dilewati"
        if bundle.get("duplikat_dilewati", 0) > 0
        else ""
    )
    status_teks = (
        f"<strong>Dataset Aktif:</strong> {bundle['source_name']} &middot; "
        f"{len(bundle['df']):,} data ({len(bundle['X_train']):,} latih / {total_uji:,} uji){info_dup}"
    )

    bc1, bc2 = st.columns([4.0, 1.0])
    with bc1:
        st.markdown(f'<div class="dataset-banner {banner_cls}">{status_teks}</div>', unsafe_allow_html=True)
    with bc2:
        if st.button("Refresh Data", key="btn_refresh_csv", icon=":material/refresh:", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

    tab_mon, tab_kelola = st.tabs([
        "Monitoring & Evaluasi",
        "Upload & Kelola Dataset",
    ])
    with tab_mon:
        _render_tab_monitoring(bundle)
    with tab_kelola:
        _render_tab_kelola(bundle)

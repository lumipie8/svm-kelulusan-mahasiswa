from pathlib import Path

import streamlit as st

from svm_model import (
    hitung_skenario_preset,
    latih_dari_dataframe,
    muat_dataset_aktif,
    muat_registry,
)
from views import monitoring, prediksi, ringkasan

st.set_page_config(
    page_title="Prediksi Kelulusan Mahasiswa — SVM Linear",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "style.css"
st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def muat_bundle(cache_key: tuple):
    reg = muat_registry()
    aktif = muat_dataset_aktif(reg)
    bundle = latih_dari_dataframe(
        aktif["df"],
        source_name=aktif["source_name"],
        is_default=aktif["is_default"],
        active_mode=aktif["active_mode"],
        active_id=aktif["active_id"],
        duplikat_dilewati=aktif["duplikat_dilewati"],
    )
    preset = hitung_skenario_preset(bundle["model"])
    return bundle, preset


reg_aktif = muat_registry()
info_aktif = muat_dataset_aktif(reg_aktif)
bundle, preset = muat_bundle(info_aktif["cache_key"])

if "menu" not in st.session_state:
    st.session_state["menu"] = "Ringkasan"

MENU_ITEMS = [
    ("Ringkasan", ":material/dashboard:"),
    ("Prediksi Mandiri", ":material/query_stats:"),
    ("Monitoring & Data", ":material/table_chart:"),
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand-block">
            <div class="brand-mark">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M22 10v6M2 10l10-5 10 5-10 5z"/>
                    <path d="M6 12v5c0 1.66 2.69 3 6 3s6-1.34 6-3v-5"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">Prediksi Kelulusan</div>
                <div class="brand-sub">SVM Linear &middot; 4 Fitur</div>
            </div>
        </div>
        <div class="nav-section-label">Menu Utama</div>
        """,
        unsafe_allow_html=True,
    )

    for label, icon in MENU_ITEMS:
        aktif = st.session_state["menu"] == label
        if st.button(
            label,
            key=f"nav_{label}",
            icon=icon,
            type="primary" if aktif else "secondary",
            width="stretch",
        ):
            st.session_state["menu"] = label
            st.rerun()

    total_data = len(bundle["df"])
    dot_cls = "" if bundle["is_default"] else "upload"
    st.markdown(
        f"""
        <div class="sidebar-footer">
            <div class="sidebar-status-card">
                <div class="sidebar-status-title">
                    <span class="status-dot {dot_cls}"></span>
                    Portal Dosen
                </div>
                <div class="sidebar-status-meta">{bundle['source_name']}</div>
                <div class="sidebar-status-meta">Data: {total_data:,} mahasiswa &middot; C = 1.0</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pilihan = st.session_state["menu"]
if pilihan == "Ringkasan":
    ringkasan.render(bundle)
elif pilihan == "Prediksi Mandiri":
    prediksi.render(bundle, preset)
else:
    monitoring.render(bundle)

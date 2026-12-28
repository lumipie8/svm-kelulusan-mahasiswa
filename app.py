from pathlib import Path

import streamlit as st

from svm_model import hitung_skenario_preset, latih_dan_evaluasi
from views import monitoring, prediksi, ringkasan

st.set_page_config(
    page_title="Prediksi Kelulusan Mahasiswa — SVM Linear",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "style.css"
st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def muat_bundle():
    bundle = latih_dan_evaluasi()
    preset = hitung_skenario_preset(bundle["model"])
    return bundle, preset


bundle, preset = muat_bundle()

if "menu" not in st.session_state:
    st.session_state["menu"] = "Ringkasan"

MENU_ITEMS = [
    ("Ringkasan", ":material/dashboard:"),
    ("Prediksi", ":material/query_stats:"),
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
                <div class="brand-sub">SVM Linear &middot; Data Mahasiswa</div>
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

    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="sidebar-status-card">
                <div class="sidebar-status-title">
                    <span class="status-dot"></span>
                    Portal Dosen
                </div>
                <div class="sidebar-status-meta">Data: 80 mahasiswa &middot; C = 1.0</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pilihan = st.session_state["menu"]
if pilihan == "Ringkasan":
    ringkasan.render(bundle)
elif pilihan == "Prediksi":
    prediksi.render(bundle, preset)
else:
    monitoring.render(bundle)

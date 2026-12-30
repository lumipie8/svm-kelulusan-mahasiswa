import csv
import hashlib
import io
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "kelulusan.csv"
BACKUP_PATH = BASE_DIR / "data" / "kelulusan_backup_default.csv"
UPLOAD_DIR = BASE_DIR / "uploaded_datasets"
REGISTRY_PATH = BASE_DIR / "dataset_registry.json"

FEATURE_COLS = [
    "nilai_uts",
    "nilai_uas",
    "tugas_harian",
    "persentase_kehadiran",
]

FEATURE_LABELS = {
    "nilai_uts": "Nilai UTS",
    "nilai_uas": "Nilai UAS",
    "tugas_harian": "Tugas Harian",
    "persentase_kehadiran": "Persentase Kehadiran",
}

# Mapping eksplisit: Tidak Lulus = 0 (skor < 0), Lulus = 1 (skor > 0)
LABEL_TO_INT = {"Tidak Lulus": 0, "Lulus": 1}
INT_TO_LABEL = {0: "Tidak Lulus", 1: "Lulus"}
CLASS_ORDER = ["Lulus", "Tidak Lulus"]

_COLUMN_ALIASES = {
    "nilai_uts": "nilai_uts",
    "uts": "nilai_uts",
    "nilai uts": "nilai_uts",
    "nilai_uas": "nilai_uas",
    "uas": "nilai_uas",
    "nilai uas": "nilai_uas",
    "tugas_harian": "tugas_harian",
    "tugas": "tugas_harian",
    "tugas harian": "tugas_harian",
    "nilai_tugas": "tugas_harian",
    "nilai tugas": "tugas_harian",
    "persentase_kehadiran": "persentase_kehadiran",
    "kehadiran": "persentase_kehadiran",
    "persentase kehadiran": "persentase_kehadiran",
    "persentase kehadiran (%)": "persentase_kehadiran",
    "absensi": "persentase_kehadiran",
    "status": "status",
    "label": "status",
    "kelulusan": "status",
    "status_kelulusan": "status",
    "status kelulusan": "status",
}


def _tulis_teks_aman(teks: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        tmp_path.write_text(teks, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except PermissionError as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise PermissionError(
            f"Tidak bisa menulis ke `{target_path.name}` karena file sedang dikunci "
            "atau dibuka oleh program lain (misalnya Microsoft Excel). "
            "Tutup file tersebut terlebih dahulu, lalu coba lagi."
        ) from exc
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _tulis_csv_aman(df: pd.DataFrame, target_path: Path) -> None:
    """Tulis CSV secara atomik (.tmp -> os.replace) dengan penanganan PermissionError ramah."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except PermissionError as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise PermissionError(
            f"Tidak bisa menulis ke `{target_path.name}` karena file sedang dikunci "
            "atau dibuka oleh program lain (misalnya Microsoft Excel). "
            "Tutup file tersebut terlebih dahulu, lalu coba simpan kembali."
        ) from exc
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _hash_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _hitung_statistik_df(df: pd.DataFrame) -> dict:
    return {
        "jumlah_baris": int(len(df)),
        "jumlah_lulus": int((df["status"] == "Lulus").sum()),
        "jumlah_tidak_lulus": int((df["status"] == "Tidak Lulus").sum()),
    }


def _sanitasi_nama_file(nama_file: str) -> str:
    dasar = Path(nama_file).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(dasar).stem).strip("_") or "dataset"
    return f"{stem}.csv"


def _path_dari_entry(entry: dict) -> Path:
    p = Path(entry["path"])
    return p if p.is_absolute() else BASE_DIR / p


def _klasifikasi_zona(skor: float) -> str:
    if skor > 1.0:
        return "Lulus (Di Luar Margin)"
    if skor < -1.0:
        return "Tidak Lulus (Di Luar Margin)"
    return "Zona Margin (±1)"


def _vektor_zona(skor_arr: np.ndarray) -> np.ndarray:
    return np.where(
        np.abs(skor_arr) <= 1.0,
        "Zona Margin (±1)",
        np.where(skor_arr > 1.0, "Lulus (Di Luar Margin)", "Tidak Lulus (Di Luar Margin)"),
    )


def _normalisasi_label(val) -> str | None:
    if pd.isna(val):
        return None
    teks = str(val).strip().lower()
    if teks in {"lulus", "1", "1.0", "ya", "true", "pass"}:
        return "Lulus"
    if teks in {"tidak lulus", "tidak_lulus", "tidak", "0", "0.0", "false", "fail"}:
        return "Tidak Lulus"
    return None


def _parse_angka_id(val) -> tuple[float | None, bool]:
    """Konversi nilai ke float, mendukung desimal koma Indonesia ('75,5' -> 75.5)."""
    if pd.isna(val):
        return None, False
    if isinstance(val, (int, float, np.number)):
        if np.isnan(val):
            return None, False
        return float(val), False
    teks = str(val).strip().replace("%", "").strip()
    if not teks:
        return None, False
    diperbaiki = False
    if "," in teks and "." not in teks:
        teks = teks.replace(",", ".")
        diperbaiki = True
    elif "," in teks and "." in teks:
        teks = teks.replace(".", "").replace(",", ".")
        diperbaiki = True
    try:
        return float(teks), diperbaiki
    except ValueError:
        return None, False


def _deteksi_encoding_dan_teks(file_bytes: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return file_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("latin-1", errors="replace"), "latin-1"


def _deteksi_delimiter(teks: str) -> str:
    baris_awal = "\n".join(teks.splitlines()[:10])
    try:
        dialect = csv.Sniffer().sniff(baris_awal, delimiters=",;")
        return dialect.delimiter
    except csv.Error:
        return ";" if baris_awal.count(";") > baris_awal.count(",") else ","


def _buat_entri_default() -> dict:
    df_def = pd.read_csv(DATA_PATH, encoding="utf-8")
    stat = _hitung_statistik_df(df_def)
    return {
        "id": "default",
        "nama_tampilan": "Dataset Default (kelulusan.csv)",
        "nama_file": "kelulusan.csv",
        "path": "data/kelulusan.csv",
        **stat,
        "waktu_upload": "Bawaan sistem",
        "hash_file": _hash_file(DATA_PATH),
        "is_default": True,
    }


def simpan_registry(reg: dict) -> None:
    _tulis_teks_aman(json.dumps(reg, indent=2, ensure_ascii=False), REGISTRY_PATH)


def muat_registry() -> dict:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_PATH.exists():
        reg = {
            "active_mode": "single",
            "active_selection": ["default"],
            "skip_duplicates": True,
            "datasets": [_buat_entri_default()],
        }
        simpan_registry(reg)
        return reg

    try:
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        reg = {
            "active_mode": "single",
            "active_selection": ["default"],
            "skip_duplicates": True,
            "datasets": [_buat_entri_default()],
        }
        simpan_registry(reg)
        return reg

    # Validasi entri fisik & sinkronkan entri default
    diubah = False
    datasets_valid = []
    punya_default = False
    for entry in reg.get("datasets", []):
        p = _path_dari_entry(entry)
        if not p.exists():
            diubah = True
            continue
        if entry.get("is_default") or entry.get("id") == "default":
            punya_default = True
            try:
                df_d = pd.read_csv(p, encoding="utf-8")
                stat_d = _hitung_statistik_df(df_d)
                h_d = _hash_file(p)
                if (
                    entry.get("jumlah_baris") != stat_d["jumlah_baris"]
                    or entry.get("hash_file") != h_d
                ):
                    entry.update(stat_d)
                    entry["hash_file"] = h_d
                    diubah = True
            except Exception:
                pass
        datasets_valid.append(entry)

    if not punya_default and DATA_PATH.exists():
        datasets_valid.insert(0, _buat_entri_default())
        diubah = True

    reg["datasets"] = datasets_valid
    id_valid = {d["id"] for d in datasets_valid}

    sel = [s for s in reg.get("active_selection", []) if s in id_valid]
    if not sel:
        sel = ["default"]
        reg["active_mode"] = "single"
        diubah = True

    if reg.get("active_mode") not in ("single", "merge"):
        reg["active_mode"] = "single"
        diubah = True
    if reg["active_mode"] == "single" and len(sel) > 1:
        sel = [sel[0]]
        diubah = True
    if reg["active_mode"] == "merge" and len(sel) < 2:
        reg["active_mode"] = "single"
        diubah = True

    reg["active_selection"] = sel
    reg.setdefault("skip_duplicates", True)

    if diubah:
        simpan_registry(reg)
    return reg


def parse_csv_upload(file_bytes: bytes, filename: str) -> dict:
    """
    Validasi CSV Re-training (WAJIB memiliki kolom `status`).
    Kompatibel delimiter koma/titik koma, desimal koma, encoding UTF-8/UTF-8-SIG/Latin-1.
    """
    teks, encoding = _deteksi_encoding_dan_teks(file_bytes)
    if not teks.strip():
        return {"ok": False, "error": "File CSV kosong. Pastikan file berisi header dan data."}

    delimiter = _deteksi_delimiter(teks)
    try:
        df_raw = pd.read_csv(
            io.StringIO(teks),
            sep=delimiter,
            dtype=str,
            keep_default_na=True,
        )
    except Exception as exc:
        return {"ok": False, "error": f"Gagal membaca struktur CSV: {exc}"}

    if df_raw.empty:
        return {"ok": False, "error": "File CSV tidak memiliki baris data."}

    rename_map = {}
    for col in df_raw.columns:
        key = str(col).strip().lower().replace("-", "_")
        if key in _COLUMN_ALIASES:
            rename_map[col] = _COLUMN_ALIASES[key]
        else:
            key_sp = " ".join(key.replace("_", " ").split())
            if key_sp in _COLUMN_ALIASES:
                rename_map[col] = _COLUMN_ALIASES[key_sp]

    df = df_raw.rename(columns=rename_map)

    if "status" not in df.columns:
        return {
            "ok": False,
            "error": (
                "Kolom `status` (Lulus / Tidak Lulus) wajib ada. "
                "Gunakan template CSV yang tersedia."
            ),
        }

    kolom_hilang = [c for c in FEATURE_COLS if c not in df.columns]
    if kolom_hilang:
        label_hilang = ", ".join(FEATURE_LABELS[c] + f" (`{c}`)" for c in kolom_hilang)
        return {
            "ok": False,
            "error": (
                f"Kolom wajib belum ditemukan: {label_hilang}. "
                "Gunakan tombol unduh template CSV sebagai acuan."
            ),
        }

    df = df.loc[:, ~df.columns.duplicated()].copy()
    total_awal = len(df)
    baris_dilewati = 0
    angka_diperbaiki = 0
    alasan_lewat = {"kosong_atau_non_angka": 0, "luar_rentang": 0, "label_invalid": 0}

    valid_rows = []
    for _, row in df.iterrows():
        item = {}
        invalid = False
        row_fixed = 0
        for col in FEATURE_COLS:
            val, fixed = _parse_angka_id(row[col])
            if val is None:
                alasan_lewat["kosong_atau_non_angka"] += 1
                invalid = True
                break
            if val < 0.0 or val > 100.0:
                alasan_lewat["luar_rentang"] += 1
                invalid = True
                break
            if fixed:
                row_fixed += 1
            item[col] = round(float(val), 1) if col != "persentase_kehadiran" else int(round(val))

        if invalid:
            baris_dilewati += 1
            continue

        lbl = _normalisasi_label(row["status"])
        if lbl is None:
            alasan_lewat["label_invalid"] += 1
            baris_dilewati += 1
            continue
        item["status"] = lbl

        angka_diperbaiki += row_fixed
        valid_rows.append(item)

    if not valid_rows:
        return {
            "ok": False,
            "error": (
                "Tidak ada baris valid yang tersisa setelah validasi. "
                "Pastikan nilai fitur berupa angka 0–100 dan kolom `status` berisi Lulus / Tidak Lulus."
            ),
        }

    df_valid = pd.DataFrame(valid_rows)
    if len(df_valid) < 10:
        return {
            "ok": False,
            "error": (
                f"Dataset minimal harus memiliki 10 baris valid "
                f"(saat ini hanya {len(df_valid)} baris valid)."
            ),
        }

    counts = df_valid["status"].value_counts().to_dict()
    if len(counts) < 2:
        ada = ", ".join(counts.keys())
        return {
            "ok": False,
            "error": (
                f"Dataset wajib memiliki kedua kelas ('Lulus' dan 'Tidak Lulus'). "
                f"Saat ini hanya ditemukan kelas: {ada}."
            ),
        }
    if min(counts.values()) < 2:
        return {
            "ok": False,
            "error": (
                "Jumlah data pada salah satu kelas kurang dari 2 baris, "
                "sehingga pembagian stratified train/test 80:20 tidak dapat dilakukan."
            ),
        }

    laporan = {
        "filename": filename,
        "encoding": encoding,
        "delimiter": "Titik koma (;)" if delimiter == ";" else "Koma (,)",
        "total_awal": total_awal,
        "total_valid": len(df_valid),
        "baris_dilewati": baris_dilewati,
        "angka_diperbaiki": angka_diperbaiki,
        "alasan_lewat": alasan_lewat,
    }
    return {"ok": True, "df": df_valid, "laporan": laporan, "error": None}


def tambah_dataset_upload(
    df_valid: pd.DataFrame,
    nama_file_asli: str,
    raw_hash: str,
    aktifkan: bool = True,
) -> dict:
    """Simpan CSV bersih ke uploaded_datasets/ dan daftarkan di dataset_registry.json."""
    reg = muat_registry()
    for d in reg["datasets"]:
        if d.get("hash_file") == raw_hash:
            return {
                "saved": False,
                "duplicate": True,
                "message": (
                    f"File dengan isi identik sudah pernah disimpan sebagai **{d['nama_file']}**. "
                    "Silakan pilih file tersebut di panel *Pilih & Kelola Dataset Tersimpan*."
                ),
            }

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    nama_aman = _sanitasi_nama_file(nama_file_asli)
    target = UPLOAD_DIR / nama_aman
    idx = 2
    while target.exists():
        stem = Path(nama_aman).stem
        target = UPLOAD_DIR / f"{stem}_{idx}.csv"
        idx += 1

    kolom = FEATURE_COLS + ["status"]
    df_clean = df_valid[kolom].copy()
    _tulis_csv_aman(df_clean, target)

    stat = _hitung_statistik_df(df_clean)
    dataset_id = f"ds_{datetime.now().strftime('%Y%m%d%H%M%S')}_{raw_hash[:6]}"
    entry = {
        "id": dataset_id,
        "nama_tampilan": f"{target.name} ({stat['jumlah_baris']:,} data)",
        "nama_file": target.name,
        "path": f"uploaded_datasets/{target.name}",
        **stat,
        "waktu_upload": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hash_file": raw_hash,
        "is_default": False,
    }
    reg["datasets"].append(entry)
    if aktifkan:
        reg["active_mode"] = "single"
        reg["active_selection"] = [dataset_id]
    simpan_registry(reg)
    return {"saved": True, "duplicate": False, "entry": entry}


def atur_dataset_aktif(mode: str, selection: list[str], skip_duplicates: bool = True) -> dict:
    reg = muat_registry()
    id_valid = {d["id"] for d in reg["datasets"]}
    sel = [s for s in selection if s in id_valid]
    if not sel:
        raise ValueError("Pilih minimal 1 dataset.")
    if mode == "merge" and len(sel) < 2:
        mode = "single"
        sel = [sel[0]]
    if mode == "single":
        sel = [sel[0]]

    reg["active_mode"] = mode
    reg["active_selection"] = sel
    reg["skip_duplicates"] = bool(skip_duplicates)
    simpan_registry(reg)
    return reg


def hapus_dataset_upload(dataset_id: str) -> dict:
    reg = muat_registry()
    target_entry = next((d for d in reg["datasets"] if d["id"] == dataset_id), None)
    if target_entry is None:
        return {"deleted": False, "message": "Dataset tidak ditemukan."}
    if target_entry.get("is_default"):
        return {"deleted": False, "message": "Dataset default (`kelulusan.csv`) dilindungi dan tidak dapat dihapus."}

    p = _path_dari_entry(target_entry)
    if p.exists():
        try:
            p.unlink()
        except PermissionError as exc:
            raise PermissionError(
                f"Tidak bisa menghapus `{target_entry['nama_file']}` karena file sedang dibuka di program lain (misalnya Excel). "
                "Tutup file tersebut lalu coba lagi."
            ) from exc

    reg["datasets"] = [d for d in reg["datasets"] if d["id"] != dataset_id]
    dialihkan_ke_default = False
    if dataset_id in reg["active_selection"]:
        sisa_sel = [s for s in reg["active_selection"] if s != dataset_id]
        if not sisa_sel:
            reg["active_mode"] = "single"
            reg["active_selection"] = ["default"]
            dialihkan_ke_default = True
        elif len(sisa_sel) == 1:
            reg["active_mode"] = "single"
            reg["active_selection"] = sisa_sel
        else:
            reg["active_selection"] = sisa_sel

    simpan_registry(reg)
    return {
        "deleted": True,
        "nama_file": target_entry["nama_file"],
        "dialihkan_ke_default": dialihkan_ke_default,
    }


def pastikan_backup_default() -> bool:
    """Buat backup kelulusan_backup_default.csv otomatis jika belum ada."""
    if not BACKUP_PATH.exists() and DATA_PATH.exists():
        tmp_bak = BACKUP_PATH.with_suffix(".csv.tmp")
        try:
            shutil.copy2(DATA_PATH, tmp_bak)
            os.replace(tmp_bak, BACKUP_PATH)
        except PermissionError as exc:
            if tmp_bak.exists():
                try:
                    tmp_bak.unlink()
                except OSError:
                    pass
            raise PermissionError(
                "Gagal membuat file cadangan `kelulusan_backup_default.csv`. "
                "Pastikan folder `data/` tidak dikunci atau dibuka di program lain."
            ) from exc
        return True
    return False


def info_backup_default() -> dict:
    if not BACKUP_PATH.exists():
        return {"ada": False, "jumlah_baris": 0}
    try:
        df_bak = pd.read_csv(BACKUP_PATH, encoding="utf-8")
        return {"ada": True, "jumlah_baris": len(df_bak)}
    except Exception:
        return {"ada": True, "jumlah_baris": 0}


def pulihkan_dataset_default() -> dict:
    if not BACKUP_PATH.exists():
        raise FileNotFoundError("File cadangan `kelulusan_backup_default.csv` belum tersedia.")
    df_bak = pd.read_csv(BACKUP_PATH, encoding="utf-8")
    _tulis_csv_aman(df_bak, DATA_PATH)
    reg = muat_registry()
    simpan_registry(reg)
    return {"path": str(DATA_PATH), "jumlah_baris": len(df_bak)}


def hapus_baris_dataset(dataset_id: str, row_indices: list[int]) -> dict:
    """Hapus baris tertentu secara permanen dari 1 file dataset dengan validasi sisa data."""
    reg = muat_registry()
    entry = next((d for d in reg["datasets"] if d["id"] == dataset_id), None)
    if entry is None:
        return {"ok": False, "error": "Dataset tidak ditemukan."}

    p = _path_dari_entry(entry)
    df = pd.read_csv(p, encoding="utf-8")
    df_sisa = df.drop(index=[i for i in row_indices if i in df.index]).reset_index(drop=True)

    if len(df_sisa) < 10:
        return {
            "ok": False,
            "error": f"Tidak bisa menghapus: sisa data hanya {len(df_sisa)} baris (minimal 10 baris valid).",
        }
    counts = df_sisa["status"].value_counts().to_dict()
    if len(counts) < 2 or min(counts.values()) < 2:
        return {
            "ok": False,
            "error": "Tidak bisa menghapus: setiap kelas (`Lulus` dan `Tidak Lulus`) wajib menyisakan minimal 2 baris.",
        }

    if entry.get("is_default"):
        pastikan_backup_default()

    _tulis_csv_aman(df_sisa, p)
    entry.update(_hitung_statistik_df(df_sisa))
    entry["hash_file"] = _hash_file(p)
    if not entry.get("is_default"):
        entry["nama_tampilan"] = f"{entry['nama_file']} ({entry['jumlah_baris']:,} data)"
    simpan_registry(reg)
    return {
        "ok": True,
        "dihapus": len(df) - len(df_sisa),
        "sisa": len(df_sisa),
        "nama_file": entry["nama_file"],
    }


def muat_dataset_aktif(reg: dict) -> dict:
    """Muat DataFrame & signature cache untuk dataset aktif (1 file atau gabungan 2+ file)."""
    by_id = {d["id"]: d for d in reg["datasets"]}
    sel = [by_id[i] for i in reg["active_selection"] if i in by_id]
    if not sel:
        sel = [by_id["default"]]

    kolom = FEATURE_COLS + ["status"]
    sig_parts = []
    dfs = []
    for entry in sel:
        p = _path_dari_entry(entry)
        st_info = p.stat()
        sig_parts.append((str(p), st_info.st_mtime, st_info.st_size))
        df_i = pd.read_csv(p, encoding="utf-8")
        df_i.columns = df_i.columns.str.strip()
        df_i["status"] = df_i["status"].astype(str).str.strip()
        dfs.append(df_i[kolom])

    if len(dfs) == 1:
        df_out = dfs[0].reset_index(drop=True)
        entry0 = sel[0]
        return {
            "df": df_out,
            "source_name": entry0["nama_file"],
            "source_display": entry0["nama_tampilan"],
            "active_mode": "single",
            "active_id": entry0["id"],
            "is_default": bool(entry0.get("is_default")),
            "duplikat_dilewati": 0,
            "cache_key": (tuple(sig_parts), "single", False),
        }

    gabung = pd.concat(dfs, ignore_index=True)
    dup_dilewati = 0
    if reg.get("skip_duplicates", True):
        sebelum = len(gabung)
        gabung = gabung.drop_duplicates(subset=kolom, keep="first").reset_index(drop=True)
        dup_dilewati = sebelum - len(gabung)

    nama_gab = f"Gabungan {len(sel)} file"
    return {
        "df": gabung,
        "source_name": nama_gab,
        "source_display": f"{nama_gab} ({len(gabung):,} data)",
        "active_mode": "merge",
        "active_id": None,
        "is_default": False,
        "duplikat_dilewati": dup_dilewati,
        "cache_key": (tuple(sig_parts), "merge", bool(reg.get("skip_duplicates", True))),
    }


def latih_dari_dataframe(
    df_raw: pd.DataFrame,
    source_name: str = "kelulusan.csv",
    is_default: bool = True,
    active_mode: str = "single",
    active_id: str | None = "default",
    duplikat_dilewati: int = 0,
) -> dict:
    df = df_raw.copy()
    df.columns = df.columns.str.strip()
    df["status"] = df["status"].astype(str).str.strip()
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    X = df[FEATURE_COLS]
    # Mapping eksplisit: Tidak Lulus = 0, Lulus = 1
    y_num = df["status"].map(LABEL_TO_INT).astype(int)

    X_train, X_test, y_train_num, y_test_num = train_test_split(
        X, y_num, test_size=0.2, random_state=42, stratify=y_num
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="linear", C=1.0, random_state=42)),
    ])
    model.fit(X_train, y_train_num)

    y_pred_num = model.predict(X_test)
    akurasi = float(accuracy_score(y_test_num, y_pred_num))
    precision = float(precision_score(y_test_num, y_pred_num, pos_label=1, zero_division=0))
    recall = float(recall_score(y_test_num, y_pred_num, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test_num, y_pred_num, pos_label=1, zero_division=0))
    benar = int((y_pred_num == y_test_num).sum())
    total_uji = int(len(y_test_num))

    y_test_lbl = y_test_num.map(INT_TO_LABEL)
    y_pred_lbl = pd.Series(y_pred_num, index=y_test_num.index).map(INT_TO_LABEL)
    cm = confusion_matrix(y_test_lbl, y_pred_lbl, labels=CLASS_ORDER)

    svm = model.named_steps["svm"]
    n_sup = svm.n_support_.tolist()
    sv_tidak_lulus = int(n_sup[0])
    sv_lulus = int(n_sup[1])
    sv_total = int(len(svm.support_vectors_))

    coef_scaled = svm.coef_[0].astype(float)
    intercept_val = float(svm.intercept_[0])

    skor_semua = model.decision_function(X).astype(float)
    pred_semua_num = model.predict(X)
    df_full = df.copy()
    df_full["split"] = "Latih"
    df_full.loc[X_test.index, "split"] = "Uji"
    df_full["prediksi"] = [INT_TO_LABEL[int(v)] for v in pred_semua_num]
    df_full["skor_margin"] = skor_semua
    df_full["zona_margin"] = _vektor_zona(skor_semua)

    return {
        "model": model,
        "source_name": source_name,
        "is_default": is_default,
        "active_mode": active_mode,
        "active_id": active_id,
        "duplikat_dilewati": duplikat_dilewati,
        "df": df_full,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train_num.map(INT_TO_LABEL),
        "y_test": y_test_lbl,
        "y_pred": y_pred_lbl,
        "akurasi": akurasi,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "benar": benar,
        "total_uji": total_uji,
        "cm": cm,
        "sv_total": sv_total,
        "sv_lulus": sv_lulus,
        "sv_tidak_lulus": sv_tidak_lulus,
        "coef": coef_scaled,
        "intercept": intercept_val,
        "feature_cols": FEATURE_COLS,
        "feature_labels": FEATURE_LABELS,
    }


def latih_dan_evaluasi() -> dict:
    reg = muat_registry()
    aktif = muat_dataset_aktif(reg)
    return latih_dari_dataframe(
        aktif["df"],
        source_name=aktif["source_name"],
        is_default=aktif["is_default"],
        active_mode=aktif["active_mode"],
        active_id=aktif["active_id"],
        duplikat_dilewati=aktif["duplikat_dilewati"],
    )


def prediksi_satuan(
    model: Pipeline,
    nilai_uts: float,
    nilai_uas: float,
    tugas_harian: float,
    persentase_kehadiran: int,
) -> dict:
    data_in = pd.DataFrame(
        [[float(nilai_uts), float(nilai_uas), float(tugas_harian), float(persentase_kehadiran)]],
        columns=FEATURE_COLS,
    )
    pred_num = int(model.predict(data_in)[0])
    status = INT_TO_LABEL[pred_num]
    skor = float(model.decision_function(data_in)[0])

    scaler = model.named_steps["scaler"]
    svm = model.named_steps["svm"]
    z_scores = scaler.transform(data_in)[0].astype(float)
    w = svm.coef_[0].astype(float)
    b = float(svm.intercept_[0])
    kontribusi = w * z_scores

    return {
        "status": status,
        "skor_margin": skor,
        "abs_skor": abs(skor),
        "di_dalam_margin": abs(skor) <= 1.0,
        "zona_margin": _klasifikasi_zona(skor),
        "z_scores": z_scores,
        "weights": w,
        "kontribusi": kontribusi,
        "intercept": b,
    }


def hitung_skenario_preset(model: Pipeline) -> dict:
    kandidat = {
        "Rajin": [
            (85.0, 88.0, 90.0, 94),
            (82.0, 85.0, 88.0, 92),
            (90.0, 92.0, 90.0, 96),
        ],
        "Area Batas": [
            (66.0, 65.0, 70.0, 75),
            (64.0, 64.0, 68.0, 75),
            (68.0, 66.0, 72.0, 72),
            (65.0, 62.0, 70.0, 76),
            (70.0, 64.0, 68.0, 70),
            (62.0, 63.0, 68.0, 78),
        ],
        "Berisiko": [
            (45.0, 42.0, 50.0, 55),
            (40.0, 38.0, 45.0, 50),
            (50.0, 45.0, 52.0, 48),
        ],
    }

    hasil = {}
    for nama, daftar in kandidat.items():
        for uts, uas, tugas, hadir in daftar:
            pred = prediksi_satuan(model, uts, uas, tugas, hadir)
            if nama == "Rajin" and pred["status"] == "Lulus" and pred["skor_margin"] >= 1.0:
                hasil[nama] = {
                    "nilai_uts": uts,
                    "nilai_uas": uas,
                    "tugas_harian": tugas,
                    "persentase_kehadiran": hadir,
                    **pred,
                }
                break
            if nama == "Area Batas" and abs(pred["skor_margin"]) < 1.0:
                hasil[nama] = {
                    "nilai_uts": uts,
                    "nilai_uas": uas,
                    "tugas_harian": tugas,
                    "persentase_kehadiran": hadir,
                    **pred,
                }
                break
            if nama == "Berisiko" and pred["status"] == "Tidak Lulus" and pred["skor_margin"] <= -1.0:
                hasil[nama] = {
                    "nilai_uts": uts,
                    "nilai_uas": uas,
                    "tugas_harian": tugas,
                    "persentase_kehadiran": hadir,
                    **pred,
                }
                break

    if len(hasil) < 3:
        defaults = {
            "Rajin": (88.0, 90.0, 92.0, 95),
            "Area Batas": (66.0, 65.0, 70.0, 75),
            "Berisiko": (42.0, 40.0, 48.0, 52),
        }
        for nama, (uts, uas, tugas, hadir) in defaults.items():
            if nama not in hasil:
                pred = prediksi_satuan(model, uts, uas, tugas, hadir)
                hasil[nama] = {
                    "nilai_uts": uts,
                    "nilai_uas": uas,
                    "tugas_harian": tugas,
                    "persentase_kehadiran": hadir,
                    **pred,
                }
    return hasil


def buat_template_csv() -> str:
    rows = [
        (85.0, 88.0, 90.0, 94, "Lulus"),
        (72.5, 75.0, 78.0, 85, "Lulus"),
        (66.0, 64.5, 70.0, 75, "Lulus"),
        (64.0, 62.0, 66.0, 72, "Tidak Lulus"),
        (55.0, 52.5, 60.0, 68, "Tidak Lulus"),
        (42.0, 40.0, 48.0, 50, "Tidak Lulus"),
        (78.0, 80.0, 82.0, 88, "Lulus"),
        (70.0, 71.0, 75.0, 80, "Lulus"),
        (58.0, 55.0, 62.0, 65, "Tidak Lulus"),
        (48.0, 45.0, 50.0, 58, "Tidak Lulus"),
        (81.0, 84.0, 86.0, 91, "Lulus"),
        (52.0, 49.0, 55.0, 60, "Tidak Lulus"),
    ]
    df = pd.DataFrame(rows, columns=FEATURE_COLS + ["status"])
    return df.to_csv(index=False, encoding="utf-8")

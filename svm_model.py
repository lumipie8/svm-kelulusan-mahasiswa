from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).resolve().parent / "data" / "kelulusan.csv"
FEATURE_COLS = ["jam_belajar", "kehadiran"]
CLASS_ORDER = ["Lulus", "Tidak Lulus"]


def latih_dan_evaluasi() -> dict:
    df_raw = pd.read_csv(DATA_PATH, encoding="utf-8")
    X = df_raw[FEATURE_COLS]
    y = df_raw["status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="linear", C=1.0, random_state=42)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    akurasi = float(accuracy_score(y_test, y_pred))
    benar = int((y_pred == y_test).sum())
    total_uji = int(len(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)

    scaler = model.named_steps["scaler"]
    svm = model.named_steps["svm"]

    sv_points = scaler.inverse_transform(svm.support_vectors_)
    sv_labels = y_train.iloc[svm.support_].to_numpy()
    sv_counts = dict(zip(svm.classes_.tolist(), svm.n_support_.tolist()))

    # Koefisien hyperplane di skala asli: w0*jam + w1*hadir + b = 0
    w_scaled = svm.coef_[0]
    b_scaled = float(svm.intercept_[0])
    w_asli = w_scaled / scaler.scale_
    b_asli = b_scaled - float(np.sum((w_scaled * scaler.mean_) / scaler.scale_))

    df_full = df_raw.copy()
    df_full["split"] = "Latih"
    df_full.loc[X_test.index, "split"] = "Uji"
    df_full["prediksi"] = model.predict(X)
    df_full["skor_margin"] = model.decision_function(X)
    df_full["zona_margin"] = np.where(
        np.abs(df_full["skor_margin"]) < 1.0,
        "Dalam Margin ±1",
        "Di Luar Margin",
    )

    return {
        "model": model,
        "df": df_full,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "akurasi": akurasi,
        "benar": benar,
        "total_uji": total_uji,
        "cm": cm,
        "sv_total": int(len(svm.support_vectors_)),
        "sv_lulus": int(sv_counts.get("Lulus", 0)),
        "sv_tidak_lulus": int(sv_counts.get("Tidak Lulus", 0)),
        "sv_points": sv_points,
        "sv_labels": sv_labels,
        "w": w_asli,
        "b": b_asli,
        "w_scaled": w_scaled,
        "b_scaled": b_scaled,
        "classes": list(svm.classes_),
    }


def prediksi_satuan(model: Pipeline, jam_belajar: float, kehadiran: int) -> dict:
    data_in = pd.DataFrame(
        [[float(jam_belajar), int(kehadiran)]],
        columns=FEATURE_COLS,
    )
    status = str(model.predict(data_in)[0])
    skor_margin = float(model.decision_function(data_in)[0])
    abs_skor = abs(skor_margin)
    return {
        "status": status,
        "skor_margin": skor_margin,
        "abs_skor": abs_skor,
        "di_dalam_margin": abs_skor < 1.0,
    }


def hitung_skenario_preset(model: Pipeline) -> dict:
    kandidat = {
        "Rajin": [
            (15.5, 92), (15.0, 90), (16.0, 92), (14.5, 88), (17.0, 95),
        ],
        "Area Batas": [
            (10.0, 74), (9.5, 72), (10.0, 72), (9.5, 75), (10.5, 70), (9.0, 75),
        ],
        "Jarang Masuk": [
            (4.0, 50), (3.5, 48), (4.5, 52), (3.0, 45), (5.0, 52),
        ],
    }

    hasil = {}
    for nama, daftar in kandidat.items():
        for jam, hadir in daftar:
            pred = prediksi_satuan(model, jam, hadir)
            if nama == "Rajin" and pred["status"] == "Lulus" and pred["abs_skor"] >= 1.0:
                hasil[nama] = {"jam_belajar": jam, "kehadiran": hadir, **pred}
                break
            if nama == "Area Batas" and pred["abs_skor"] < 1.0:
                hasil[nama] = {"jam_belajar": jam, "kehadiran": hadir, **pred}
                break
            if nama == "Jarang Masuk" and pred["status"] == "Tidak Lulus" and pred["abs_skor"] >= 1.0:
                hasil[nama] = {"jam_belajar": jam, "kehadiran": hadir, **pred}
                break

    if len(hasil) != 3:
        raise ValueError(f"Tidak semua skenario preset valid ditemukan: {list(hasil.keys())}")
    return hasil

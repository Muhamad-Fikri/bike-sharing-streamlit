import datetime as dt
import json
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    DATA_PATH,
    DAY_MAP,
    MODELS_DIR,
    REQUIRED_RAW_COLS,
    SEASON_MAP,
    WEATHER_MAP,
    enrich_for_eda,
    prepare_features,
)

st.set_page_config(
    page_title="Bike Sharing Demand — Kelompok 12",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return enrich_for_eda(df)


@st.cache_data
def load_json(filename: str) -> dict:
    with open(MODELS_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_artifact(filename: str) -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / filename)


@st.cache_resource
def load_pickle_model(filename: str):
    with open(MODELS_DIR / filename, "rb") as f:
        return pickle.load(f)


# Validasi keberadaan data dan artefak model
if not DATA_PATH.exists():
    st.error(
        "File `data/train.csv` tidak ditemukan. Pastikan dataset *Bike Sharing Demand* "
        "diletakkan di `data/train.csv` sebelum menjalankan aplikasi."
    )
    st.stop()

if not (MODELS_DIR / "best_model.pkl").exists():
    st.error(
        "Artefak model di folder `models/` belum tersedia. "
        "Jalankan perintah `python train_model.py` terlebih dahulu."
    )
    st.stop()

df = load_dataset()
meta = load_json("metadata.json")
eda_diag = load_json("eda_diagnostics.json")
pca_info = load_json("pca_summary.json")
metrics_df = load_csv_artifact("metrics.csv")
test_pred_df = load_csv_artifact("test_predictions.csv")
fi_df = load_csv_artifact("feature_importance.csv")
km_scores = load_csv_artifact("kmeans_scores.csv")
km_profile = load_csv_artifact("kmeans_profile.csv")
km_sample = load_csv_artifact("kmeans_sample.csv")
best_model = load_pickle_model("best_model.pkl")

# Sidebar Navigasi
with st.sidebar:
    st.title("🚲 Bike Sharing ML")
    st.caption("UAS Machine Learning • Kelompok 12 (05TPLE013)")
    page = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Eksplorasi Data (EDA)",
            "Reduksi Dimensi (PCA)",
            "Evaluasi Model & Metrik",
            "Segmentasi K-Means",
            "Prediksi Interaktif",
            "Tentang & Kontak",
        ],
    )
    st.divider()
    st.markdown(
        f"**Model Aktif:** {meta['best_model_name']}  \n"
        f"**RMSLE Uji:** `{meta['best_rmsle']:.4f}`  \n"
        f"**R² Uji:** `{meta['best_r2']:.4f}`"
    )

# ==========================================================
# 1. BERANDA
# ==========================================================
if page == "Beranda":
    st.title("Dashboard Prediksi Bike Sharing Demand")
    st.markdown(
        "Aplikasi web berbasis **Streamlit** untuk analisis eksploratif (*EDA*), mitigasi "
        "10 masalah kritis data, reduksi dimensi **PCA**, perbandingan algoritma regresi & "
        "klasterisasi (adaptasi Bab 3–7 buku referensi), hingga **prediksi penyewaan sepeda per jam**."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data Latih", f"{eda_diag['rows']:,} baris")
    c2.metric("Jumlah Kolom Asli", f"{eda_diag['cols']} kolom")
    c3.metric("RMSLE Terbaik", f"{meta['best_rmsle']:.4f}", "Semakin kecil semakin baik", delta_color="off")
    c4.metric("Skor R² Terbaik", f"{meta['best_r2']:.4f}", f"MAE {meta['best_mae']:.1f} unit", delta_color="off")

    st.subheader("Alur Kerja Proyek")
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown(
            """
            1. **Pemahaman & Pembersihan Data** — Validasi *missing value* (`0`), duplikasi (`0`), serta penanganan anomali sensor `windspeed = 0` dengan *binary flag* dan `KNNImputer`.
            2. **Pencegahan Data Leakage & Feature Engineering** — Menghapus sub-target `casual` & `registered`, mengekstrak fitur waktu (`year`, `month`, `day`, `dayofweek`, `hour`), dan *cyclic encoding* (`sin`/`cos`).
            3. **Reduksi Dimensi (PCA)** — Mengatasi multikolinearitas antara `temp` dan `atemp` (`r ≈ 0.98`) dengan ambang variansi 95%.
            4. **Pemodelan & Evaluasi (Bab 3–7)** — Melatih SVR, Decision Tree, Random Forest (dengan & tanpa PCA), Bayesian Ridge, HistGradientBoosting, serta K-Means Clustering.
            5. **Deployment** — Model terbaik diserialisasi ke format `pickle` lalu di-deploy gratis melalui GitHub dan Streamlit Community Cloud.
            """
        )
    with col_b:
        st.info(
            f"**Model Terpilih:** {meta['best_model_name']}\n\n"
            f"- Data Latih (80%): `{meta['train_size']:,}` baris\n"
            f"- Data Uji (20%): `{meta['test_size']:,}` baris\n"
            f"- RMSE: `{meta['best_rmse']:.2f}` | MAE: `{meta['best_mae']:.2f}`\n"
            f"- Periode Data: Capital Bikeshare 2011–2012"
        )

    st.subheader("Pratinjau Dataset (`train.csv`)")
    st.dataframe(df.head(15)[["datetime", "season_label", "workingday_label", "weather_label", "temp", "humidity", "windspeed", "casual", "registered", "count"]], width="stretch", hide_index=True)

    st.download_button(
        label="Unduh Sampel Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="bike_sharing_train_eda.csv",
        mime="text/csv",
    )

# ==========================================================
# 2. EKSPLORASI DATA (EDA)
# ==========================================================
elif page == "Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data & Diagnostik Kritis (EDA)")

    with st.expander("Filter Data Interaktif", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        sel_year = f1.multiselect("Tahun", sorted(df["year"].unique()), default=sorted(df["year"].unique()))
        sel_season = f2.multiselect("Musim", list(SEASON_MAP.values()), default=list(SEASON_MAP.values()))
        sel_weather = f3.multiselect("Cuaca", list(WEATHER_MAP.values()), default=list(WEATHER_MAP.values()))
        sel_wd = f4.multiselect("Tipe Hari", ["Hari Kerja", "Akhir Pekan / Libur"], default=["Hari Kerja", "Akhir Pekan / Libur"])

    dff = df[
        df["year"].isin(sel_year)
        & df["season_label"].isin(sel_season)
        & df["weather_label"].isin(sel_weather)
        & df["workingday_label"].isin(sel_wd)
    ]

    if dff.empty:
        st.warning("Tidak ada baris yang cocok dengan kombinasi filter tersebut.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baris Terfilter", f"{len(dff):,}")
    k2.metric("Rata-rata Sewa / Jam", f"{dff['count'].mean():.1f}")
    k3.metric("Median Sewa / Jam", f"{dff['count'].median():.0f}")
    k4.metric("Puncak Tertinggi", f"{dff['count'].max():,.0f}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Distribusi & Statistik",
        "Pola Waktu & Subpopulasi",
        "Cuaca & Korelasi",
        "Diagnostik 10 Masalah Kritis",
    ])

    with tab1:
        g1, g2 = st.columns(2)
        with g1:
            fig_raw = px.histogram(
                dff, x="count", nbins=40,
                title=f"Distribusi Target count (Skewness = {dff['count'].skew():.2f})",
                color_discrete_sequence=["#0F766E"],
            )
            st.plotly_chart(fig_raw, width="stretch")
        with g2:
            fig_log = px.histogram(
                np.log1p(dff["count"]), nbins=40,
                title=f"Distribusi Setelah log1p(count) (Skewness = {np.log1p(dff['count']).skew():.2f})",
                labels={"value": "log1p(count)"},
                color_discrete_sequence=["#0284C7"],
            )
            st.plotly_chart(fig_log, width="stretch")

        st.subheader("Statistik Deskriptif Fitur Numerik")
        desc_cols = ["temp", "atemp", "humidity", "windspeed", "casual", "registered", "count"]
        st.dataframe(dff[desc_cols].describe().T.round(2), width="stretch")

    with tab2:
        hourly = dff.groupby(["hour", "workingday_label"], as_index=False)["count"].mean()
        fig_hour = px.line(
            hourly, x="hour", y="count", color="workingday_label", markers=True,
            title="Rata-rata Penyewaan per Jam: Hari Kerja vs Akhir Pekan/Libur",
            labels={"hour": "Jam (0–23)", "count": "Rata-rata Sewa", "workingday_label": "Tipe Hari"},
        )
        fig_hour.update_xaxes(dtick=1)
        st.plotly_chart(fig_hour, width="stretch")

        c_l, c_r = st.columns(2)
        with c_l:
            monthly = dff.groupby(["year", "month"], as_index=False)["count"].mean()
            monthly["year"] = monthly["year"].astype(str)
            fig_month = px.line(
                monthly, x="month", y="count", color="year", markers=True,
                title="Tren Rata-rata Sewa Bulanan (2011 vs 2012)",
                labels={"month": "Bulan", "count": "Rata-rata Sewa", "year": "Tahun"},
            )
            fig_month.update_xaxes(dtick=1)
            st.plotly_chart(fig_month, width="stretch")
        with c_r:
            fig_season = px.box(
                dff, x="season_label", y="count", color="season_label",
                title="Sebaran Penyewaan Berdasarkan Musim",
                labels={"season_label": "Musim", "count": "Total Sewa"},
            )
            fig_season.update_layout(showlegend=False)
            st.plotly_chart(fig_season, width="stretch")

    with tab3:
        corr_cols = ["temp", "atemp", "humidity", "windspeed", "hour", "month", "workingday", "casual", "registered", "count"]
        corr_mat = dff[corr_cols].corr().round(2)
        fig_corr = px.imshow(
            corr_mat, text_auto=True, aspect="auto",
            color_continuous_scale="Tealrose", zmin=-1, zmax=1,
            title="Matriks Korelasi Pearson",
        )
        st.plotly_chart(fig_corr, width="stretch")

        fig_sc = px.scatter(
            dff.sample(min(2000, len(dff)), random_state=42),
            x="temp", y="count", color="weather_label", opacity=0.65,
            title="Hubungan Suhu (°C) vs Jumlah Sewa Berdasarkan Cuaca (Sampel Maks. 2.000 Baris)",
            labels={"temp": "Suhu (°C)", "count": "Total Sewa", "weather_label": "Cuaca"},
        )
        st.plotly_chart(fig_sc, width="stretch")

    with tab4:
        st.markdown("Ringkasan diagnostik dari laporan **10 Masalah Kritis EDA Kelompok 12** yang dihitung langsung pada `train.csv`:")
        d1, d2, d3 = st.columns(3)
        d1.metric("Nilai windspeed = 0", f"{eda_diag['windspeed_zero_count']:,} baris", f"{eda_diag['windspeed_zero_pct']}% (diimputasi KNNImputer)", delta_color="off")
        d2.metric("Outlier Valid (Tukey IQR)", f"{eda_diag['iqr_outlier_count']:,} baris", f"{eda_diag['iqr_outlier_pct']}% (tidak dihapus!)", delta_color="off")
        d3.metric("Korelasi temp vs atemp", f"{eda_diag['temp_atemp_corr']:.4f}", "Multikolinearitas tinggi", delta_color="off")

        v1, v2 = st.columns(2)
        with v1:
            st.markdown("**VIF Sebelum Drop `atemp`**")
            st.dataframe(pd.DataFrame(eda_diag["vif_before_drop_atemp"].items(), columns=["Fitur", "VIF"]), width="stretch", hide_index=True)
        with v2:
            st.markdown("**VIF Sesudah Drop `atemp`**")
            st.dataframe(pd.DataFrame(eda_diag["vif_after_drop_atemp"].items(), columns=["Fitur", "VIF"]), width="stretch", hide_index=True)

        st.markdown("**Perbandingan Deteksi Hubungan Fitur (Pearson vs Spearman vs Mutual Information)**")
        assoc_df = pd.DataFrame(eda_diag["feature_association"])
        assoc_melt = assoc_df.melt(id_vars="Fitur", var_name="Metrik", value_name="Skor")
        fig_assoc = px.bar(
            assoc_melt, x="Fitur", y="Skor", color="Metrik", barmode="group",
            title="Mutual Information Menangkap Pola Non-Linear pada Fitur Jam (hour)",
        )
        st.plotly_chart(fig_assoc, width="stretch")

        st.info(
            f"**Uji Subpopulasi (Multimodalitas `workingday`):** Rata-rata Akhir Pekan/Libur = **{eda_diag['workingday_mean_0']}** vs "
            f"Hari Kerja = **{eda_diag['workingday_mean_1']}** (t = `{eda_diag['workingday_tstat']}`, p-value = `{eda_diag['workingday_pvalue']:.2e}`).  \n"
            f"**Deteksi Outlier MAD (Modified Z-Score > 3.5):** `{eda_diag['mad_outlier_count']}` baris; "
            f"**Skewness `windspeed`:** `{eda_diag['windspeed_skew_before']}` → `{eda_diag['windspeed_skew_after_log1p']}` setelah `log1p`."
        )

# ==========================================================
# 3. REDUKSI DIMENSI (PCA)
# ==========================================================
elif page == "Reduksi Dimensi (PCA)":
    st.title("Reduksi Dimensi PCA pada Fitur Cuaca")
    st.markdown(
        "Mengacu pada **Laporan Praktikum PCA Kelompok 12 (Pekan 4)**, fitur cuaca "
        "`temp`, `atemp`, `humidity`, dan `windspeed` distandardisasi terlebih dahulu di data latih "
        "lalu direduksi menggunakan *Principal Component Analysis* (ambang variansi **95%**)."
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Dimensi Asli Fitur Cuaca", f"{len(pca_info['features'])} kolom")
    p2.metric("Komponen Utama (Threshold 95%)", f"{pca_info['n_components_95']} PC")
    p3.metric("Total Variansi PC1 + PC2", f"{pca_info['cumulative_variance_ratio'][1]*100:.1f}%")

    pc_labels = [f"PC{i+1}" for i in range(len(pca_info["explained_variance_ratio"]))]
    fig_scree = go.Figure()
    fig_scree.add_trace(go.Bar(
        x=pc_labels,
        y=pca_info["explained_variance_ratio"],
        name="Individual Explained Variance",
        marker_color="#0F766E",
    ))
    fig_scree.add_trace(go.Scatter(
        x=pc_labels,
        y=pca_info["cumulative_variance_ratio"],
        name="Cumulative Explained Variance",
        mode="lines+markers",
        line=dict(color="#DC2626", width=3),
    ))
    fig_scree.add_hline(y=0.95, line_dash="dash", line_color="#1D4ED8", annotation_text="Threshold 95%")
    fig_scree.update_layout(
        title="Scree Plot — Explained Variance Ratio Fitur Cuaca",
        yaxis_title="Rasio Variansi",
        yaxis_range=[0, 1.1],
    )
    st.plotly_chart(fig_scree, width="stretch")

    st.subheader("Matriks Bobot (Loadings) Komponen Utama")
    st.dataframe(pd.DataFrame(pca_info["loadings"]), width="stretch", hide_index=True)
    st.caption(
        "Komponen **PC1** menyerap korelasi ganda antara `temp` dan `atemp`, sehingga multikolinearitas "
        "berkurang tanpa membuang sinyal suhu maupun kelembapan."
    )

# ==========================================================
# 4. EVALUASI MODEL & METRIK
# ==========================================================
elif page == "Evaluasi Model & Metrik":
    st.title("Evaluasi Model Regresi & Perbandingan Metrik")
    st.markdown(
        "Seluruh model dievaluasi pada **20% data uji** (`random_state=42`) dengan metrik regresi standar. "
        "**RMSLE** (*Root Mean Squared Logarithmic Error*) menjadi metrik utama karena lebih adil terhadap "
        "fluktuasi penyewaan dini hari vs jam sibuk (sesuai Laporan EDA Kelompok 12)."
    )

    st.subheader("Tabel Perbandingan Model (Adaptasi Bab 3–5 & 7)")
    styled_metrics = metrics_df.style.format(
        {"RMSLE": "{:.4f}", "RMSE": "{:.2f}", "MAE": "{:.2f}", "R2": "{:.4f}"}
    ).highlight_min(subset=["RMSLE", "RMSE", "MAE"], color="#D1FAE5").highlight_max(subset=["R2"], color="#D1FAE5")
    st.dataframe(styled_metrics, width="stretch", hide_index=True)

    m1, m2 = st.columns(2)
    with m1:
        fig_rmsle = px.bar(
            metrics_df.sort_values("RMSLE", ascending=True),
            x="RMSLE", y="Model", orientation="h", text="RMSLE",
            title="Perbandingan RMSLE (Lebih Rendah = Lebih Baik)",
            color="RMSLE", color_continuous_scale="Teal_r",
        )
        fig_rmsle.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_rmsle, width="stretch")
    with m2:
        fig_r2 = px.bar(
            metrics_df.sort_values("R2", ascending=True),
            x="R2", y="Model", orientation="h", text="R2",
            title="Perbandingan Skor R² (Lebih Tinggi = Lebih Baik)",
            color="R2", color_continuous_scale="Teal",
        )
        fig_r2.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_r2, width="stretch")

    t_act, t_res, t_fi = st.tabs(["Actual vs Predicted", "Distribusi Residual", "Feature Importance"])
    with t_act:
        sample_tp = test_pred_df.sample(min(800, len(test_pred_df)), random_state=42)
        max_val = float(max(sample_tp["actual"].max(), sample_tp["predicted"].max()))
        fig_avp = px.scatter(
            sample_tp, x="actual", y="predicted", color="hour", opacity=0.65,
            title=f"Actual vs Predicted — {meta['best_model_name']} (Sampel 800 Data Uji)",
            labels={"actual": "Sewa Aktual", "predicted": "Sewa Prediksi", "hour": "Jam"},
        )
        fig_avp.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(color="#DC2626", dash="dash"))
        st.plotly_chart(fig_avp, width="stretch")
    with t_res:
        fig_res = px.histogram(
            test_pred_df, x="residual", nbins=45,
            title="Distribusi Residual (Aktual - Prediksi)",
            labels={"residual": "Error (Aktual - Prediksi)"},
            color_discrete_sequence=["#0284C7"],
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#DC2626")
        st.plotly_chart(fig_res, width="stretch")
    with t_fi:
        fig_fi = px.bar(
            fi_df.sort_values("Importance", ascending=True),
            x="Importance", y="Fitur", orientation="h",
            title="Top 15 Fitur Paling Berpengaruh (Random Forest — Bab 5)",
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_fi, width="stretch")

# ==========================================================
# 5. SEGMENTASI K-MEANS (ADAPTASI BAB 6)
# ==========================================================
elif page == "Segmentasi K-Means":
    st.title("Segmentasi Pola Penyewaan dengan K-Means (Bab 6)")
    st.markdown(
        "Analisis *unsupervised learning* menggunakan `KMeans` pada fitur siklus jam, suhu, "
        "kelembapan, hari kerja, dan volume sewa. Evaluasi memakai **Silhouette Score** "
        "(*catatan teknis: rentang $-1$ hingga $+1$, **semakin mendekati $+1$ semakin baik***)."
    )

    k1, k2 = st.columns(2)
    with k1:
        fig_sil = px.line(
            km_scores, x="K", y="Silhouette", markers=True,
            title="Uji Silhouette Score untuk K = 2 hingga 7",
        )
        st.plotly_chart(fig_sil, width="stretch")
    with k2:
        fig_elb = px.line(
            km_scores, x="K", y="Inertia", markers=True,
            title="Metode Elbow (Inertia) untuk K = 2 hingga 7",
        )
        st.plotly_chart(fig_elb, width="stretch")

    st.subheader("Profil 4 Klaster Operasional (Diurutkan dari Rata-rata Sewa Terendah)")
    st.dataframe(km_profile, width="stretch", hide_index=True)

    c_s, c_b = st.columns(2)
    with c_s:
        fig_ks = px.scatter(
            km_sample, x="hour", y="count", color="cluster_label", opacity=0.65,
            title="Sebaran Klaster Berdasarkan Jam vs Jumlah Sewa",
            labels={"hour": "Jam", "count": "Jumlah Sewa", "cluster_label": "Klaster"},
        )
        fig_ks.update_xaxes(dtick=2)
        st.plotly_chart(fig_ks, width="stretch")
    with c_b:
        fig_kb = px.box(
            km_sample, x="cluster", y="count", color="cluster_label",
            title="Distribusi Volume Sewa per Klaster",
            labels={"cluster": "ID Klaster", "count": "Jumlah Sewa", "cluster_label": "Klaster"},
        )
        st.plotly_chart(fig_kb, width="stretch")

# ==========================================================
# 6. PREDIKSI INTERAKTIF
# ==========================================================
elif page == "Prediksi Interaktif":
    st.title("Prediksi Jumlah Penyewaan Sepeda")
    st.caption(f"Menggunakan model terbaik: **{meta['best_model_name']}** (tersimpan di `models/best_model.pkl`).")

    tab_single, tab_batch = st.tabs(["Prediksi Tunggal", "Prediksi Batch (Upload CSV)"])

    with tab_single:
        with st.form("form_prediksi"):
            col1, col2, col3 = st.columns(3)
            with col1:
                sel_date = st.date_input(
                    "Tanggal (Rentang Data 2011–2012)",
                    value=dt.date(2012, 6, 15),
                    min_value=dt.date(2011, 1, 1),
                    max_value=dt.date(2012, 12, 31),
                )
                sel_hour = st.slider("Jam (0–23)", min_value=0, max_value=23, value=17)
                holiday = st.selectbox("Hari Libur Nasional?", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            with col2:
                default_wd = 1 if (sel_date.weekday() < 5 and holiday == 0) else 0
                workingday = st.selectbox(
                    "Hari Kerja?",
                    options=[0, 1],
                    index=default_wd,
                    format_func=lambda x: "Hari Kerja (1)" if x == 1 else "Akhir Pekan/Libur (0)",
                )
                season = st.selectbox("Musim", options=list(SEASON_MAP.keys()), index=1, format_func=lambda k: SEASON_MAP[k])
                weather = st.selectbox("Kondisi Cuaca", options=list(WEATHER_MAP.keys()), index=0, format_func=lambda k: WEATHER_MAP[k])
            with col3:
                temp = st.number_input("Suhu Aktual (°C)", min_value=0.0, max_value=45.0, value=24.0, step=0.5)
                atemp = st.number_input("Suhu Terasa / atemp (°C)", min_value=0.0, max_value=50.0, value=27.0, step=0.5)
                humidity = st.slider("Kelembapan (%)", min_value=0, max_value=100, value=55)
                windspeed = st.number_input("Kecepatan Angin", min_value=0.0, max_value=60.0, value=12.0, step=0.5)

            submitted = st.form_submit_button("Prediksi Permintaan")

        if submitted:
            row_df = pd.DataFrame([{
                "datetime": f"{sel_date.strftime('%Y-%m-%d')} {sel_hour:02d}:00:00",
                "season": season,
                "holiday": holiday,
                "workingday": workingday,
                "weather": weather,
                "temp": temp,
                "atemp": atemp,
                "humidity": humidity,
                "windspeed": windspeed,
            }])
            X_input = prepare_features(row_df)
            pred_val = float(np.clip(best_model.predict(X_input)[0], 0, None))
            pred_int = int(round(pred_val))

            # Pembanding historis pada jam & tipe hari yang sama
            hist_slice = df[(df["hour"] == sel_hour) & (df["workingday"] == workingday)]["count"]
            hist_mean = float(hist_slice.mean()) if not hist_slice.empty else float(df["count"].mean())
            delta_vs_hist = pred_int - hist_mean

            if pred_int < 50:
                kategori = "Rendah (Jam Sepi)"
            elif pred_int < 180:
                kategori = "Sedang (Operasional Normal)"
            elif pred_int < 350:
                kategori = "Tinggi (Siapkan Armada Tambahan)"
            else:
                kategori = "Sangat Tinggi / Peak Hour"

            st.success(f"Estimasi penyewaan sepeda pada **{sel_date.strftime('%d-%m-%Y')} pukul {sel_hour:02d}:00** ({DAY_MAP[sel_date.weekday()]}) adalah **{pred_int:,} unit**.")
            r1, r2, r3 = st.columns(3)
            r1.metric("Prediksi Total Sewa", f"{pred_int:,} sepeda")
            r2.metric("Rata-rata Historis (Jam & Tipe Hari Sama)", f"{hist_mean:.1f} sepeda", f"{delta_vs_hist:+.1f} vs historis")
            r3.metric("Kategori Permintaan", kategori)

            if windspeed == 0:
                st.info("Catatan: Nilai `windspeed = 0` terdeteksi sebagai potensi anomali sensor, sehingga otomatis diimputasi oleh `KNNImputer` di dalam pipeline.")

    with tab_batch:
        st.markdown(
            "Unggah file CSV (misalnya `test.csv` dari Kaggle Bike Sharing Demand) dengan kolom wajib: "
            "`datetime, season, holiday, workingday, weather, temp, atemp, humidity, windspeed`."
        )
        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                missing_cols = [c for c in REQUIRED_RAW_COLS if c not in batch_raw.columns]
                if missing_cols:
                    st.error(f"Kolom wajib berikut tidak ditemukan: {missing_cols}")
                else:
                    X_batch = prepare_features(batch_raw)
                    preds = np.round(np.clip(best_model.predict(X_batch), 0, None)).astype(int)
                    result_df = batch_raw.copy()
                    result_df["predicted_count"] = preds

                    st.success(f"Berhasil memprediksi **{len(result_df):,} baris**.")
                    st.dataframe(result_df.head(20), width="stretch", hide_index=True)

                    fig_b = px.line(
                        result_df.head(200), x="datetime", y="predicted_count",
                        title="Pratinjau Prediksi (Maks. 200 Baris Pertama)",
                    )
                    st.plotly_chart(fig_b, width="stretch")

                    st.download_button(
                        label="Unduh Hasil Prediksi (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_bike_sharing.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses file CSV: {exc}")

# ==========================================================
# 7. TENTANG & KONTAK
# ==========================================================
elif page == "Tentang & Kontak":
    st.title("Tentang Proyek & Kelompok 12")
    st.markdown(
        """
        Proyek ini disusun untuk memenuhi **Ujian Akhir Semester (UAS) Mata Kuliah Machine Learning**  
        Program Studi **S1 Teknik Informatika — Fakultas Ilmu Komputer, Universitas Pamulang**.

        **Identitas Kelompok 12 (Kelas `05TPLE013`)**
        * Muhamad Viktor — NIM `241011400941`
        * Sayid Abdullah — NIM `241011401766`
        * Muhamad Fikri — NIM `241011403011`

        **Dosen Pengampu:** Farizi Ilham, S.Kom., M.Kom.
        """
    )

    st.subheader("Referensi & Sumber Data")
    st.markdown(
        """
        * Dataset: **Bike Sharing Demand** (Capital Bikeshare / Kaggle) — 10.886 baris × 12 kolom (`train.csv`).
        * Buku Panduan: Abu Tholib, M.Kom. (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit*. Pustaka Nurja.
        * Lingkungan Pelatihan Model: `scikit-learn` `{sk}`, `pandas` `{pd}`, `numpy` `{np}`.
        """.format(
            sk=meta["sklearn_version"],
            pd=meta["pandas_version"],
            np=meta["numpy_version"],
        )
    )
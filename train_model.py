import json
import pickle
import numpy as np
import pandas as pd
import sklearn
from scipy import stats

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import KNNImputer
from sklearn.linear_model import BayesianRidge, LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from utils import DATA_PATH, MODELS_DIR, prepare_features


def compute_vif(df_num: pd.DataFrame) -> dict:
    """Menghitung Variance Inflation Factor tanpa ketergantungan statsmodels."""
    vif_result = {}
    cols = list(df_num.columns)
    for col in cols:
        others = [c for c in cols if c != col]
        lr = LinearRegression().fit(df_num[others], df_num[col])
        r2 = r2_score(df_num[col], lr.predict(df_num[others]))
        vif_val = float(1.0 / (1.0 - r2)) if r2 < 0.999999 else float("inf")
        vif_result[col] = round(vif_val, 3)
    return vif_result


def build_preprocessors():
    # Pipeline tanpa atemp (mengatasi multikolinearitas temp vs atemp r ≈ 0.98)
    preproc_standard = ColumnTransformer(
        transformers=[
            (
                "weather",
                Pipeline([
                    ("imputer", KNNImputer(n_neighbors=5)),
                    ("scaler", RobustScaler()),
                ]),
                ["temp", "humidity", "windspeed"],
            ),
            (
                "time_num",
                StandardScaler(),
                ["year", "day", "hour", "hour_sin", "hour_cos"],
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["season", "weather", "month", "dayofweek"],
            ),
            (
                "bin",
                "passthrough",
                ["holiday", "workingday", "wind_is_missing"],
            ),
        ]
    )

    # Pipeline dengan PCA 95% variansi pada 4 fitur cuaca (Laporan Pekan 4 Kel. 12)
    preproc_pca = ColumnTransformer(
        transformers=[
            (
                "weather_pca",
                Pipeline([
                    ("imputer", KNNImputer(n_neighbors=5)),
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=0.95, random_state=42)),
                ]),
                ["temp", "atemp", "humidity", "windspeed"],
            ),
            (
                "time_num",
                StandardScaler(),
                ["year", "day", "hour", "hour_sin", "hour_cos"],
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["season", "weather", "month", "dayofweek"],
            ),
            (
                "bin",
                "passthrough",
                ["holiday", "workingday", "wind_is_missing"],
            ),
        ]
    )
    return preproc_standard, preproc_pca


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan di {DATA_PATH}. "
            "Unduh train.csv dari Kaggle Bike Sharing Demand dan letakkan di folder data/."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset dimuat: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    # ==========================================================
    # 1. DIAGNOSTIK 10 MASALAH KRITIS EDA (Laporan Kel. 12)
    # ==========================================================
    X_all = prepare_features(df)
    y_all = df["count"].astype(float).values

    weather_raw = df[["temp", "atemp", "humidity", "windspeed"]].copy()
    vif_before = compute_vif(weather_raw)
    vif_after = compute_vif(weather_raw[["temp", "humidity", "windspeed"]])

    fitur_uji = ["hour", "temp", "atemp", "humidity", "workingday", "weather", "season"]
    X_uji = X_all[fitur_uji].fillna(0)
    mi_vals = mutual_info_regression(X_uji, y_all, random_state=42)
    corr_comp = []
    for col, mi in zip(fitur_uji, mi_vals):
        corr_comp.append({
            "Fitur": col,
            "Pearson (|r|)": round(float(abs(stats.pearsonr(X_uji[col], y_all)[0])), 4),
            "Spearman (|rho|)": round(float(abs(stats.spearmanr(X_uji[col], y_all)[0])), 4),
            "Mutual Info": round(float(mi), 4),
        })

    q1 = df["count"].quantile(0.25)
    q3 = df["count"].quantile(0.75)
    iqr_upper = float(q3 + 1.5 * (q3 - q1))
    iqr_outliers = int((df["count"] > iqr_upper).sum())

    med = np.median(y_all)
    mad = np.median(np.abs(y_all - med))
    mod_z = 0.6745 * np.abs(y_all - med) / mad
    mad_outliers = int((mod_z > 3.5).sum())

    # Uji t multimodalitas hari kerja vs akhir pekan/libur
    wd0 = df[df["workingday"] == 0]["count"]
    wd1 = df[df["workingday"] == 1]["count"]
    t_stat, p_val = stats.ttest_ind(wd0, wd1, equal_var=False)

    eda_diagnostics = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated(subset=["datetime"]).sum()),
        "windspeed_zero_count": int((df["windspeed"] == 0).sum()),
        "windspeed_zero_pct": round(float((df["windspeed"] == 0).mean() * 100), 2),
        "windspeed_skew_before": round(float(df["windspeed"].skew()), 3),
        "windspeed_skew_after_log1p": round(float(np.log1p(df["windspeed"]).skew()), 3),
        "count_skew_before": round(float(df["count"].skew()), 3),
        "count_skew_after_log1p": round(float(np.log1p(df["count"]).skew()), 3),
        "temp_atemp_corr": round(float(df["temp"].corr(df["atemp"])), 4),
        "vif_before_drop_atemp": vif_before,
        "vif_after_drop_atemp": vif_after,
        "feature_association": corr_comp,
        "iqr_upper_bound": round(iqr_upper, 2),
        "iqr_outlier_count": iqr_outliers,
        "iqr_outlier_pct": round(iqr_outliers / len(df) * 100, 2),
        "mad_outlier_count": mad_outliers,
        "workingday_mean_0": round(float(wd0.mean()), 2),
        "workingday_mean_1": round(float(wd1.mean()), 2),
        "workingday_tstat": round(float(t_stat), 3),
        "workingday_pvalue": float(p_val),
    }
    with open(MODELS_DIR / "eda_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(eda_diagnostics, f, indent=2)

    # ==========================================================
    # 2. TRAIN-TEST SPLIT (80/20, konsisten dengan Laporan Kel. 12)
    # ==========================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42
    )

    # ==========================================================
    # 3. ANALISIS PCA FITUR CUACA (Laporan Pekan 4 Kel. 12)
    # ==========================================================
    pca_cols = ["temp", "atemp", "humidity", "windspeed"]
    pca_prep = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("scaler", StandardScaler()),
    ])
    X_tr_w = pca_prep.fit_transform(X_train[pca_cols])
    pca_full = PCA(random_state=42).fit(X_tr_w)
    explained = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(explained)
    n_comp_95 = int(np.argmax(cum_var >= 0.95) + 1)

    loadings = pd.DataFrame(
        pca_full.components_.T,
        index=pca_cols,
        columns=[f"PC{i+1}" for i in range(len(pca_cols))],
    ).round(4)

    pca_summary = {
        "features": pca_cols,
        "explained_variance_ratio": [round(float(v), 4) for v in explained],
        "cumulative_variance_ratio": [round(float(v), 4) for v in cum_var],
        "n_components_95": n_comp_95,
        "loadings": loadings.reset_index(names="Fitur").to_dict(orient="records"),
    }
    with open(MODELS_DIR / "pca_summary.json", "w", encoding="utf-8") as f:
        json.dump(pca_summary, f, indent=2)

    # ==========================================================
    # 4. PELATIHAN & KOMPARASI MODEL (Adaptasi Bab 3–5 & 7)
    # ==========================================================
    preproc_std, preproc_pca = build_preprocessors()

    # Batas kedalaman RF dijaga agar file pickle tetap ringan untuk GitHub (<100 MB)
    model_specs = [
        ("Bayesian Ridge (Bab 7)", preproc_std, BayesianRidge()),
        ("SVR RBF (Bab 3)", preproc_std, SVR(kernel="rbf", C=10.0, epsilon=0.1, cache_size=500)),
        (
            "Decision Tree (Bab 4)",
            preproc_std,
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
        ),
        (
            "Random Forest (Bab 5)",
            preproc_std,
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "Random Forest + PCA (Bab 5 & Pekan 4)",
            preproc_pca,
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "HistGradientBoosting (Benchmark)",
            preproc_std,
            HistGradientBoostingRegressor(
                max_iter=200, max_depth=8, learning_rate=0.08, random_state=42
            ),
        ),
    ]

    metrics_rows = []
    fitted_models = {}
    predictions_map = {}

    for name, prep, est in model_specs:
        print(f"Melatih model: {name} ...")
        pipe = Pipeline([("prep", prep), ("reg", est)])
        model = TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        model.fit(X_train, y_train)
        y_pred = np.clip(model.predict(X_test), 0, None)

        rmse = root_mean_squared_error(y_test, y_pred)
        rmsle = root_mean_squared_log_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        metrics_rows.append({
            "Model": name,
            "RMSLE": round(float(rmsle), 4),
            "RMSE": round(float(rmse), 2),
            "MAE": round(float(mae), 2),
            "R2": round(float(r2), 4),
        })
        fitted_models[name] = model
        predictions_map[name] = y_pred
        print(f"  -> RMSLE={rmsle:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f} | R2={r2:.4f}")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSLE").reset_index(drop=True)
    metrics_df.to_csv(MODELS_DIR / "metrics.csv", index=False)

    best_name = metrics_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    print(f"\nModel terbaik berdasarkan RMSLE terendah: {best_name}")

    # Simpan model terbaik menggunakan pickle sesuai panduan Bab 3–7
    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    # Simpan sampel hasil prediksi data uji untuk grafik Actual vs Predicted & Residual
    test_pred_df = X_test[["hour", "workingday", "season", "weather", "temp"]].copy()
    test_pred_df["actual"] = y_test
    test_pred_df["predicted"] = np.round(predictions_map[best_name], 1)
    test_pred_df["residual"] = np.round(test_pred_df["actual"] - test_pred_df["predicted"], 1)
    test_pred_df.to_csv(MODELS_DIR / "test_predictions.csv", index=False)

    # Simpan Feature Importance dari Random Forest (Bab 5)
    rf_model = fitted_models["Random Forest (Bab 5)"]
    try:
        feat_names = rf_model.regressor_.named_steps["prep"].get_feature_names_out()
        importances = rf_model.regressor_.named_steps["reg"].feature_importances_
        fi_df = (
            pd.DataFrame({"Fitur": feat_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        fi_df["Fitur"] = fi_df["Fitur"].str.replace(r"^(weather|time_num|cat|bin)__", "", regex=True)
        fi_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    except Exception as exc:
        print(f"Lewati feature importance: {exc}")

    # ==========================================================
    # 5. SEGMENTASI K-MEANS CLUSTERING (Adaptasi Bab 6)
    # ==========================================================
    print("\nMelatih K-Means Clustering (K=2..7) ...")
    cluster_cols = ["hour_sin", "hour_cos", "temp", "humidity", "workingday", "count"]
    df_cluster = X_all[["hour_sin", "hour_cos", "temp", "humidity", "workingday", "hour"]].copy()
    df_cluster["count"] = y_all

    km_scaler = StandardScaler()
    X_km_scaled = km_scaler.fit_transform(df_cluster[cluster_cols])

    k_scores = []
    for k in range(2, 8):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels_tmp = km_tmp.fit_predict(X_km_scaled)
        sil = silhouette_score(X_km_scaled, labels_tmp, sample_size=2000, random_state=42)
        k_scores.append({
            "K": k,
            "Inertia": round(float(km_tmp.inertia_), 2),
            "Silhouette": round(float(sil), 4),
        })
    pd.DataFrame(k_scores).to_csv(MODELS_DIR / "kmeans_scores.csv", index=False)

    # Pilih K=4 agar profil jam sewa mudah diinterpretasikan secara operasional
    k_selected = 4
    kmeans_final = KMeans(n_clusters=k_selected, random_state=42, n_init="auto")
    df_cluster["cluster_raw"] = kmeans_final.fit_predict(X_km_scaled)

    # Urutkan label klaster berdasarkan rata-rata count dari terendah ke tertinggi
    order = df_cluster.groupby("cluster_raw")["count"].mean().sort_values().index.tolist()
    label_names = [
        "Permintaan Rendah (Dini Hari / Sepi)",
        "Permintaan Menengah (Reguler)",
        "Permintaan Tinggi (Aktif)",
        "Permintaan Puncak (Jam Sibuk / Favorit)",
    ]
    remap = {old: new for new, old in enumerate(order)}
    name_map = {i: label_names[i] for i in range(k_selected)}

    df_cluster["cluster"] = df_cluster["cluster_raw"].map(remap)
    df_cluster["cluster_label"] = df_cluster["cluster"].map(name_map)

    profile_df = (
        df_cluster.groupby(["cluster", "cluster_label"], as_index=False)
        .agg(
            Jumlah_Data=("count", "count"),
            Rata_Count=("count", "mean"),
            Median_Count=("count", "median"),
            Rata_Suhu=("temp", "mean"),
            Rata_Kelembapan=("humidity", "mean"),
            Proporsi_Hari_Kerja=("workingday", "mean"),
        )
        .round(2)
    )
    profile_df.to_csv(MODELS_DIR / "kmeans_profile.csv", index=False)

    # Simpan sampel 2.000 titik untuk visualisasi cepat di Streamlit
    df_cluster[["hour", "temp", "humidity", "workingday", "count", "cluster", "cluster_label"]].sample(
        n=min(2000, len(df_cluster)), random_state=42
    ).to_csv(MODELS_DIR / "kmeans_sample.csv", index=False)

    with open(MODELS_DIR / "kmeans_model.pkl", "wb") as f:
        pickle.dump({"scaler": km_scaler, "kmeans": kmeans_final, "label_map": name_map}, f)

    metadata = {
        "best_model_name": best_name,
        "best_rmsle": float(metrics_df.iloc[0]["RMSLE"]),
        "best_rmse": float(metrics_df.iloc[0]["RMSE"]),
        "best_mae": float(metrics_df.iloc[0]["MAE"]),
        "best_r2": float(metrics_df.iloc[0]["R2"]),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSelesai! Seluruh artefak model dan ringkasan tersimpan di folder models/.")


if __name__ == "__main__":
    main()
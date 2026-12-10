import os
import warnings
import joblib
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="NeoRisk Analytics",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM STYLING (LIGHT & DARK THEME SAFE)
# ==========================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(13, 148, 136, 0.16), rgba(14, 116, 144, 0.08));
            border: 1px solid rgba(13, 148, 136, 0.30);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #0d9488;
            background: rgba(13, 148, 136, 0.14);
            border: 1px solid rgba(13, 148, 136, 0.30);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 1rem;
            opacity: 0.85;
            margin: 0;
        }
        .kpi-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            opacity: 0.75;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.8rem;
            margin-top: 0.25rem;
            opacity: 0.8;
        }
        .result-card-alive {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.38);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .result-card-died {
            background: rgba(244, 63, 94, 0.12);
            border: 1px solid rgba(244, 63, 94, 0.38);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .section-card {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            padding: 0.55rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# PATHS & DATA LOADING
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "neonatal_mortality_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "neonatal_rf_model.joblib")
MODEL_COMP_PATH = os.path.join(BASE_DIR, "model_comparison.csv")
CV_PATH = os.path.join(BASE_DIR, "cross_validation_results.csv")
FEAT_IMP_PATH = os.path.join(BASE_DIR, "feature_importance.csv")
CLUSTER_EVAL_PATH = os.path.join(BASE_DIR, "cluster_evaluation.csv")
CLUSTER_RES_PATH = os.path.join(BASE_DIR, "neonatal_cluster_results.csv")

OUTCOME_DOMAIN = ["Alive", "Died"]
OUTCOME_COLORS = ["#0D9488", "#E11D48"]


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset and add a cleaned complication label for visual analytics."""
    raw = pd.read_csv(path)
    raw["Complication_Label"] = raw["Delivery_Complications"].fillna("Not recorded")
    return raw


def train_rf_bundle(data_path: str) -> dict:
    """Train the Random Forest pipeline from dataset as a version-safe fallback."""
    raw = pd.read_csv(data_path)
    raw["Delivery_Complications"] = raw["Delivery_Complications"].fillna("Not recorded")

    numeric_features = [
        "Birth_Weight_kg",
        "Gestational_Age_weeks",
        "Maternal_Age_years",
        "Antenatal_Visits",
        "Breastfeeding_Initiation_hrs",
    ]
    categorical_features = ["Delivery_Complications", "Place_of_Delivery"]
    predictor_features = numeric_features + categorical_features

    X = raw[predictor_features].copy()
    y = (raw["Neonatal_Outcome"] == "Died").astype(int)

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=6,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    return {
        "model": rf_pipeline,
        "features": predictor_features,
        "target_mapping": {"Alive": 0, "Died": 1},
    }


@st.cache_resource
def load_model_bundle(model_path: str, data_path: str) -> dict:
    """Load serialized model bundle, retraining cleanly if missing or scikit-learn versions differ."""
    if os.path.exists(model_path):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                loaded = joblib.load(model_path)
            if isinstance(loaded, dict) and "model" in loaded:
                return loaded
        except Exception:
            pass
    return train_rf_bundle(data_path)


@st.cache_data
def load_optional_csv(path: str) -> pd.DataFrame | None:
    """Load an optional analysis CSV file if present."""
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Render a styled KPI summary card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if not os.path.exists(DATA_PATH):
    st.error("Dataset tidak ditemukan (`neonatal_mortality_dataset.csv`).")
    st.stop()

df = load_dataset(DATA_PATH)
bundle = load_model_bundle(MODEL_PATH, DATA_PATH)
model = bundle["model"]

model_comp_df = load_optional_csv(MODEL_COMP_PATH)
cv_df = load_optional_csv(CV_PATH)
feat_imp_df = load_optional_csv(FEAT_IMP_PATH)
cluster_eval_df = load_optional_csv(CLUSTER_EVAL_PATH)
cluster_res_df = load_optional_csv(CLUSTER_RES_PATH)

total_obs = len(df)
alive_count = int((df["Neonatal_Outcome"] == "Alive").sum())
died_count = int((df["Neonatal_Outcome"] == "Died").sum())
recorded_comp_count = int(df["Delivery_Complications"].notna().sum())

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 👶 NeoRisk Analytics")
    st.caption("Neonatal Outcome Prediction & Clinical Risk Explorer")
    st.divider()

    st.markdown("**Ringkasan Dataset**")
    st.write(f"- Total Observasi: **{total_obs}**")
    st.write(f"- Alive: **{alive_count}** ({alive_count / total_obs:.1%})")
    st.write(f"- Died: **{died_count}** ({died_count / total_obs:.1%})")

    st.divider()
    st.markdown("**Model Aktif**")
    st.write("- Algoritma: **Random Forest**")
    st.write("- Jumlah Fitur: **7 fitur klinis**")
    if cv_df is not None and "Random Forest" in cv_df["Model"].values:
        rf_cv = cv_df.loc[cv_df["Model"] == "Random Forest"].iloc[0]
        st.write(f"- 5-Fold CV Accuracy: **{rf_cv['accuracy_mean']:.2%}**")
        st.write(f"- 5-Fold CV ROC-AUC: **{rf_cv['auc_mean']:.4f}**")

    st.divider()
    st.caption(
        "Catatan: Aplikasi ini ditujukan untuk demonstrasi akademik dan eksplorasi data "
        "(Universitas Sriwijaya), bukan untuk diagnosis klinis."
    )

# ==========================================
# HERO HEADER
# ==========================================

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">MACHINE LEARNING • NEONATAL ANALYTICS</div>
        <h1 class="hero-title">NeoRisk Analytics</h1>
        <p class="hero-subtitle">
            Dashboard analitik interaktif untuk eksplorasi faktor risiko neonatal, segmentasi klaster,
            dan prediksi outcome berbasis Random Forest.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# NAVIGATION TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Overview",
        "🩺 Prediction",
        "🔬 Data Analysis",
        "🤖 Model & Clusters",
    ]
)

# ==========================================
# TAB 1 - OVERVIEW
# ==========================================

with tab1:
    st.subheader("Ringkasan Kohort Neonatal")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Observations", f"{total_obs:,}", "Seluruh catatan persalinan")
    with k2:
        render_kpi_card("Outcome: Alive", f"{alive_count:,}", f"{alive_count / total_obs:.1%} dari total kohort")
    with k3:
        render_kpi_card("Outcome: Died", f"{died_count:,}", f"{died_count / total_obs:.1%} dari total kohort")
    with k4:
        render_kpi_card(
            "Komplikasi Tercatat",
            f"{recorded_comp_count:,}",
            f"{total_obs - recorded_comp_count:,} belum tercatat",
        )

    st.write("")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Distribusi Neonatal Outcome")
        outcome_summary = (
            df["Neonatal_Outcome"]
            .value_counts()
            .rename_axis("Outcome")
            .reset_index(name="Count")
        )
        outcome_summary["Share"] = outcome_summary["Count"] / total_obs
        donut = (
            alt.Chart(outcome_summary)
            .mark_arc(innerRadius=58, outerRadius=105)
            .encode(
                theta=alt.Theta("Count:Q"),
                color=alt.Color(
                    "Outcome:N",
                    scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                    legend=alt.Legend(title="Outcome", orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Outcome:N", title="Outcome"),
                    alt.Tooltip("Count:Q", title="Jumlah"),
                    alt.Tooltip("Share:Q", title="Persentase", format=".1%"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(donut, width="stretch")

    with c2:
        st.markdown("#### Tempat Persalinan vs Outcome")
        place_chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Place_of_Delivery:N", title="Tempat Persalinan", sort="-y"),
                y=alt.Y("count():Q", title="Jumlah Observasi"),
                color=alt.Color(
                    "Neonatal_Outcome:N",
                    scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                    legend=alt.Legend(title="Outcome", orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Place_of_Delivery:N", title="Tempat Persalinan"),
                    alt.Tooltip("Neonatal_Outcome:N", title="Outcome"),
                    alt.Tooltip("count():Q", title="Jumlah"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(place_chart, width="stretch")

    c3, c4 = st.columns([1.2, 1])

    with c3:
        st.markdown("#### Komplikasi Persalinan vs Outcome")
        comp_chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Complication_Label:N", title="Komplikasi", sort="-x"),
                x=alt.X("count():Q", title="Jumlah Observasi"),
                color=alt.Color(
                    "Neonatal_Outcome:N",
                    scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                    legend=alt.Legend(title="Outcome", orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Complication_Label:N", title="Komplikasi"),
                    alt.Tooltip("Neonatal_Outcome:N", title="Outcome"),
                    alt.Tooltip("count():Q", title="Jumlah"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(comp_chart, width="stretch")

    with c4:
        st.markdown("#### Kelengkapan Data (Missing Value)")
        raw_cols = [c for c in df.columns if c != "Complication_Label"]
        missing = pd.DataFrame(
            {
                "Kolom": raw_cols,
                "Missing": df[raw_cols].isna().sum().values,
                "Completeness": (1 - df[raw_cols].isna().mean().values) * 100,
            }
        )
        st.dataframe(
            missing,
            hide_index=True,
            width="stretch",
            column_config={
                "Completeness": st.column_config.ProgressColumn(
                    "Completeness (%)",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                )
            },
        )

# ==========================================
# TAB 2 - PREDICTION
# ==========================================

with tab2:
    st.subheader("Simulasi Prediksi Outcome Neonatal")
    st.caption(
        "Masukkan parameter klinis ibu dan bayi di bawah ini untuk menghitung probabilitas prediksi model Random Forest."
    )

    form_col, result_col = st.columns([1.05, 1], gap="large")

    with form_col:
        with st.form("prediction_form"):
            st.markdown("##### Parameter Klinis Bayi & Ibu")
            f1, f2 = st.columns(2)

            with f1:
                birth_weight = st.number_input(
                    "Birth Weight (kg)",
                    min_value=0.1,
                    max_value=10.0,
                    value=2.8,
                    step=0.05,
                    help="Berat badan lahir bayi dalam kilogram (< 2.5 kg tergolong BBLR).",
                )
                gestational_age = st.number_input(
                    "Gestational Age (weeks)",
                    min_value=20,
                    max_value=45,
                    value=37,
                    help="Usia kehamilan saat persalinan dalam minggu (< 37 minggu tergolong prematur).",
                )
                maternal_age = st.number_input(
                    "Maternal Age (years)",
                    min_value=10,
                    max_value=60,
                    value=25,
                    help="Usia ibu saat melahirkan.",
                )
                antenatal_visits = st.number_input(
                    "Antenatal Visits",
                    min_value=0,
                    max_value=30,
                    value=4,
                    help="Jumlah kunjungan pemeriksaan kehamilan (ANC).",
                )

            with f2:
                complication = st.selectbox(
                    "Delivery Complications",
                    ["Not recorded", "Asphyxia", "Sepsis", "Preeclampsia"],
                    help="Komplikasi persalinan yang tercatat.",
                )
                place = st.selectbox(
                    "Place of Delivery",
                    ["Hospital", "Clinic", "Home"],
                    help="Lokasi pelaksanaan persalinan.",
                )
                breastfeeding = st.number_input(
                    "Breastfeeding Initiation (hours)",
                    min_value=0,
                    max_value=72,
                    value=1,
                    help="Waktu inisiasi menyusu dini setelah lahir (dalam jam).",
                )

            submit = st.form_submit_button(
                "Jalankan Prediksi",
                type="primary",
                width="stretch",
            )

    with result_col:
        st.markdown("##### Hasil Prediksi & Indikator")

        if submit:
            input_data = pd.DataFrame(
                {
                    "Birth_Weight_kg": [birth_weight],
                    "Gestational_Age_weeks": [gestational_age],
                    "Maternal_Age_years": [maternal_age],
                    "Antenatal_Visits": [antenatal_visits],
                    "Delivery_Complications": [complication],
                    "Place_of_Delivery": [place],
                    "Breastfeeding_Initiation_hrs": [breastfeeding],
                }
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
            prob_alive = float(probabilities[0])
            prob_died = float(probabilities[1])
            predicted_label = "Died" if prediction == 1 else "Alive"

            card_class = "result-card-died" if predicted_label == "Died" else "result-card-alive"
            status_icon = "⚠️ Risiko Tinggi (Died)" if predicted_label == "Died" else "✅ Risiko Rendah (Alive)"

            st.markdown(
                f"""
                <div class="{card_class}">
                    <div style="font-size: 0.85rem; font-weight: 600; opacity: 0.8;">Model Prediction</div>
                    <div style="font-size: 1.55rem; font-weight: 700; margin: 0.15rem 0 0.4rem 0;">{status_icon}</div>
                    <div style="font-size: 0.92rem;">
                        Probabilitas Alive: <b>{prob_alive:.2%}</b> &nbsp;|&nbsp;
                        Probabilitas Died: <b>{prob_died:.2%}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            with m1:
                st.metric("Probability Alive", f"{prob_alive:.2%}")
                st.progress(prob_alive)
            with m2:
                st.metric("Probability Died", f"{prob_died:.2%}")
                st.progress(prob_died)

            st.markdown("**Rule-Based Indicators**")
            indicators = []
            if birth_weight < 2.5:
                indicators.append("Berat badan lahir berada di bawah 2,5 kg.")
            if gestational_age < 37:
                indicators.append("Usia kehamilan berada di bawah 37 minggu.")
            if complication in ["Asphyxia", "Sepsis", "Preeclampsia"]:
                indicators.append(f"Terdapat komplikasi yang tercatat dalam input ({complication}).")
            if complication == "Not recorded":
                indicators.append("Informasi komplikasi belum tercatat.")
            if place == "Home":
                indicators.append(
                    "Persalinan tercatat di rumah. Akses dan ketersediaan pelayanan kesehatan perlu dipertimbangkan."
                )

            if indicators:
                for item in indicators:
                    st.write(f"- {item}")
            else:
                st.write("Tidak ada indikator tambahan berdasarkan aturan sederhana ini.")

            st.warning(
                "HASIL INI HANYA UNTUK DEMONSTRASI AKADEMIK. "
                "Probabilitas model belum divalidasi atau dikalibrasi untuk penggunaan klinis. "
                "Hasil prediksi tidak dapat digunakan sebagai diagnosis, penentuan tindakan, "
                "atau pengganti pemeriksaan tenaga kesehatan."
            )
        else:
            st.info(
                "Isi formulir di sebelah kiri lalu tekan **Jalankan Prediksi** untuk melihat estimasi "
                "probabilitas model Random Forest dan indikator risiko."
            )

# ==========================================
# TAB 3 - DATA ANALYSIS
# ==========================================

with tab3:
    st.subheader("Exploratory Data Analysis")

    flt1, flt2 = st.columns(2)
    with flt1:
        selected_outcomes = st.multiselect(
            "Filter Outcome",
            options=OUTCOME_DOMAIN,
            default=OUTCOME_DOMAIN,
        )
    with flt2:
        place_options = sorted(df["Place_of_Delivery"].dropna().unique().tolist())
        selected_places = st.multiselect(
            "Filter Place of Delivery",
            options=place_options,
            default=place_options,
        )

    filtered_df = df[
        df["Neonatal_Outcome"].isin(selected_outcomes)
        & df["Place_of_Delivery"].isin(selected_places)
    ].copy()

    if filtered_df.empty:
        st.warning("Tidak ada data yang sesuai dengan filter saat ini.")
    else:
        a1, a2 = st.columns(2)

        with a1:
            st.markdown("#### Distribusi Birth Weight (kg)")
            bw_hist = (
                alt.Chart(filtered_df)
                .mark_bar(opacity=0.8)
                .encode(
                    x=alt.X("Birth_Weight_kg:Q", bin=alt.Bin(maxbins=20), title="Birth Weight (kg)"),
                    y=alt.Y("count():Q", title="Frekuensi"),
                    color=alt.Color(
                        "Neonatal_Outcome:N",
                        scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                        legend=alt.Legend(title="Outcome", orient="bottom"),
                    ),
                    tooltip=[
                        alt.Tooltip("Neonatal_Outcome:N", title="Outcome"),
                        alt.Tooltip("count():Q", title="Jumlah"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(bw_hist, width="stretch")

        with a2:
            st.markdown("#### Distribusi Gestational Age (weeks)")
            ga_hist = (
                alt.Chart(filtered_df)
                .mark_bar(opacity=0.85)
                .encode(
                    x=alt.X("Gestational_Age_weeks:O", title="Gestational Age (weeks)"),
                    y=alt.Y("count():Q", title="Frekuensi"),
                    color=alt.Color(
                        "Neonatal_Outcome:N",
                        scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                        legend=alt.Legend(title="Outcome", orient="bottom"),
                    ),
                    tooltip=[
                        alt.Tooltip("Gestational_Age_weeks:O", title="Gestational Age"),
                        alt.Tooltip("Neonatal_Outcome:N", title="Outcome"),
                        alt.Tooltip("count():Q", title="Jumlah"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(ga_hist, width="stretch")

        st.markdown("#### Hubungan Gestational Age & Birth Weight")
        scatter = (
            alt.Chart(filtered_df)
            .mark_circle(size=75, opacity=0.75)
            .encode(
                x=alt.X("Gestational_Age_weeks:Q", title="Gestational Age (weeks)", scale=alt.Scale(zero=False)),
                y=alt.Y("Birth_Weight_kg:Q", title="Birth Weight (kg)", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Neonatal_Outcome:N",
                    scale=alt.Scale(domain=OUTCOME_DOMAIN, range=OUTCOME_COLORS),
                    legend=alt.Legend(title="Outcome", orient="bottom"),
                ),
                tooltip=[
                    "Birth_Weight_kg",
                    "Gestational_Age_weeks",
                    "Maternal_Age_years",
                    "Complication_Label",
                    "Place_of_Delivery",
                    "Neonatal_Outcome",
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(scatter, width="stretch")

        st.markdown("#### Rata-rata Karakteristik berdasarkan Outcome")
        outcome_stats = (
            filtered_df.groupby("Neonatal_Outcome")[
                [
                    "Birth_Weight_kg",
                    "Gestational_Age_weeks",
                    "Maternal_Age_years",
                    "Antenatal_Visits",
                    "Breastfeeding_Initiation_hrs",
                ]
            ]
            .mean()
            .round(2)
            .reset_index()
        )
        st.dataframe(outcome_stats, hide_index=True, width="stretch")

        st.markdown("#### Dataset Preview")
        preview_cols = [c for c in filtered_df.columns if c != "Complication_Label"]
        st.dataframe(filtered_df[preview_cols].head(50), hide_index=True, width="stretch")

# ==========================================
# TAB 4 - MODEL & CLUSTERS
# ==========================================

with tab4:
    st.subheader("Evaluasi Model & Segmentasi K-Means")

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("#### Perbandingan Performa Model (Test Set)")
        if model_comp_df is not None:
            comp_chart = (
                alt.Chart(model_comp_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Model:N", sort="-x", title="Model"),
                    x=alt.X("ROC-AUC:Q", scale=alt.Scale(domain=[0, 1.05]), title="ROC-AUC"),
                    color=alt.condition(
                        alt.datum.Model == "Random Forest",
                        alt.value("#0D9488"),
                        alt.value("#64748B"),
                    ),
                    tooltip=[
                        "Model",
                        alt.Tooltip("Accuracy:Q", format=".3f"),
                        alt.Tooltip("Precision:Q", format=".3f"),
                        alt.Tooltip("Recall:Q", format=".3f"),
                        alt.Tooltip("F1-Score:Q", format=".3f"),
                        alt.Tooltip("ROC-AUC:Q", format=".4f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(comp_chart, width="stretch")
            st.dataframe(model_comp_df.round(4), hide_index=True, width="stretch")
        else:
            st.info("File `model_comparison.csv` tidak tersedia.")

    with m_col2:
        st.markdown("#### Permutation Feature Importance (Random Forest)")
        if feat_imp_df is not None:
            imp_chart = (
                alt.Chart(feat_imp_df)
                .mark_bar(color="#0D9488", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Feature:N", sort="-x", title="Fitur"),
                    x=alt.X("Importance:Q", title="Permutation Importance (ROC-AUC)"),
                    tooltip=[
                        "Feature",
                        alt.Tooltip("Importance:Q", format=".4f"),
                        alt.Tooltip("Std:Q", format=".4f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(imp_chart, width="stretch")
            st.dataframe(feat_imp_df.round(4), hide_index=True, width="stretch")
        else:
            st.info("File `feature_importance.csv` tidak tersedia.")

    st.divider()
    st.markdown("#### Segmentasi Klaster K-Means")

    cl1, cl2 = st.columns([1.4, 1])
    with cl1:
        if cluster_res_df is not None:
            cluster_scatter = (
                alt.Chart(cluster_res_df)
                .mark_circle(size=75, opacity=0.78)
                .encode(
                    x=alt.X("Gestational_Age_weeks:Q", title="Gestational Age (weeks)", scale=alt.Scale(zero=False)),
                    y=alt.Y("Birth_Weight_kg:Q", title="Birth Weight (kg)", scale=alt.Scale(zero=False)),
                    color=alt.Color("Cluster:N", legend=alt.Legend(title="Cluster", orient="bottom")),
                    tooltip=[
                        "Cluster",
                        "Neonatal_Outcome",
                        "Birth_Weight_kg",
                        "Gestational_Age_weeks",
                        "Delivery_Complications",
                        "Place_of_Delivery",
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(cluster_scatter, width="stretch")
        else:
            st.info("File `neonatal_cluster_results.csv` tidak tersedia.")

    with cl2:
        if cluster_eval_df is not None:
            st.markdown("**Evaluasi Jumlah Cluster (K)**")
            st.dataframe(cluster_eval_df.round(4), hide_index=True, width="stretch")
        if cluster_res_df is not None:
            st.markdown("**Proporsi Outcome per Cluster (%)**")
            cl_outcome = (
                pd.crosstab(cluster_res_df["Cluster"], cluster_res_df["Neonatal_Outcome"], normalize="index") * 100
            ).round(1).reset_index()
            st.dataframe(cl_outcome, hide_index=True, width="stretch")

st.divider()
st.caption("NeoRisk Analytics | Machine Learning Project | Universitas Sriwijaya")

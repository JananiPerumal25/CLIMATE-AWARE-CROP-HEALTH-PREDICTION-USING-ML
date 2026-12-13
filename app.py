"""
Crop Health ML Dashboard
------------------------
Streamlit app for exploring an agriculture dataset end to end:
cleaning -> visualisation -> correlation -> clustering -> classification.

Run locally:  streamlit run app.py
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Crop Health ML Dashboard", page_icon="🌾", layout="wide")

APP_DIR = Path(__file__).parent
DATA_CANDIDATES = [
    APP_DIR / "data" / "agriculture_dataset.csv",
    APP_DIR / "data" / "agriculture_dataset.csv.gz",
]
DEFAULT_TARGET = "Crop_Health_Label"
ID_LIKE_COLUMNS = ["GPS_Coordinates"]  # looks like an identifier, not a measurement
RANGE_RULES = {  # physically valid ranges
    "Canopy_Coverage": (0, 100),
    "NDVI": (-1, 1),
    "SAVI": (-1, 1),
}
CLUSTER_DEFAULTS = [
    "NDVI", "SAVI", "Chlorophyll_Content", "Leaf_Area_Index", "Canopy_Coverage",
    "Temperature", "Humidity", "Rainfall", "Soil_Moisture", "Soil_pH",
    "Organic_Matter", "Wind_Speed",
]
SEED = 42


# ----------------------------------------------------------------------------
# Data loading and cleaning
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data...")
def load_csv(source):
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    return pd.read_csv(source)


@st.cache_data(show_spinner="Cleaning data...")
def clean_data(_df, data_key, drop_dupes, impute, apply_ranges, outlier_method, drop_ids):
    """Return (cleaned_df, report_dict). `data_key` only exists to invalidate the cache."""
    df = _df.copy()
    report = {"rows_before": len(df), "cols_before": df.shape[1]}

    if drop_dupes:
        n = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        report["duplicates_removed"] = n - len(df)

    if impute:
        filled = {}
        for c in df.columns:
            miss = int(df[c].isna().sum())
            if miss:
                if pd.api.types.is_numeric_dtype(df[c]):
                    df[c] = df[c].fillna(df[c].median())
                else:
                    df[c] = df[c].fillna(df[c].mode().iloc[0])
                filled[c] = miss
        report["missing_filled"] = filled

    if apply_ranges:
        clipped = {}
        for c, (lo, hi) in RANGE_RULES.items():
            if c in df.columns:
                bad = int(((df[c] < lo) | (df[c] > hi)).sum())
                if bad:
                    df[c] = df[c].clip(lo, hi)
                    clipped[c] = bad
        report["range_clipped"] = clipped

    if drop_ids:
        dropped = [c for c in ID_LIKE_COLUMNS if c in df.columns]
        df = df.drop(columns=dropped)
        report["columns_dropped"] = dropped

    cont = [
        c for c in df.select_dtypes(include="number").columns
        if df[c].nunique() > 10
    ]
    if outlier_method == "Winsorize (clip to 1st-99th percentile)":
        for c in cont:
            lo, hi = df[c].quantile([0.01, 0.99])
            df[c] = df[c].clip(lo, hi)
        report["outliers"] = f"Winsorized {len(cont)} continuous columns"
    elif outlier_method == "Remove rows outside 1.5 x IQR":
        n = len(df)
        q1, q3 = df[cont].quantile(0.25), df[cont].quantile(0.75)
        iqr = q3 - q1
        mask = ~((df[cont] < (q1 - 1.5 * iqr)) | (df[cont] > (q3 + 1.5 * iqr))).any(axis=1)
        df = df[mask].reset_index(drop=True)
        report["outliers"] = f"Removed {n - len(df):,} rows with IQR outliers"
    else:
        report["outliers"] = "No outlier handling"

    report["rows_after"] = len(df)
    report["cols_after"] = df.shape[1]
    return df, report


def column_groups(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    discrete = [c for c in df.columns if df[c].nunique() <= 10]
    continuous = [c for c in numeric if df[c].nunique() > 10]
    return numeric, discrete, continuous


def take_sample(df, n):
    return df.sample(min(n, len(df)), random_state=SEED) if len(df) > n else df


@st.cache_data(show_spinner="Computing correlations...")
def compute_corr(_df, data_key, method):
    return _df.select_dtypes(include="number").corr(method=method)


@st.cache_data(show_spinner="Running K-Means...")
def run_kmeans(_df, data_key, feats, k, n):
    sdf = take_sample(_df, n)
    X = StandardScaler().fit_transform(sdf[list(feats)])
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    coords = PCA(n_components=2, random_state=SEED).fit_transform(X)
    sil = silhouette_score(X, km.labels_, sample_size=min(5000, len(X)), random_state=SEED)
    return sdf.index.to_numpy(), km.labels_, coords, km.cluster_centers_, float(sil)


@st.cache_data(show_spinner="Scanning k = 2..10...")
def elbow_scan(_df, data_key, feats):
    sdf = take_sample(_df, 10000)
    X = StandardScaler().fit_transform(sdf[list(feats)])
    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=3000, random_state=SEED)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Sidebar: data source + cleaning options
# ----------------------------------------------------------------------------
st.sidebar.title("🌾 Crop ML Dashboard")
st.sidebar.header("1. Data")

uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type=["csv", "gz"])
raw, data_key = None, None
if uploaded is not None:
    raw = load_csv(uploaded.getvalue())
    data_key = f"upload-{uploaded.name}-{uploaded.size}"
else:
    for path in DATA_CANDIDATES:
        if path.exists():
            raw = load_csv(str(path))
            data_key = f"file-{path.name}-{path.stat().st_size}"
            break

if raw is None:
    st.title("🌾 Crop Health ML Dashboard")
    st.error(
        "No dataset found. Put `agriculture_dataset.csv` (or `.csv.gz`) in the `data/` "
        "folder, or upload a CSV using the sidebar."
    )
    st.stop()

st.sidebar.header("2. Cleaning")
opt_dupes = st.sidebar.checkbox("Remove duplicate rows", True)
opt_impute = st.sidebar.checkbox("Fill missing values (median / mode)", True)
opt_ranges = st.sidebar.checkbox(
    "Clip physically invalid values", True,
    help="Canopy_Coverage to 0-100, NDVI and SAVI to -1..1",
)
opt_ids = st.sidebar.checkbox(
    "Drop identifier-like columns", True, help="GPS_Coordinates looks like an ID, not a feature"
)
opt_outliers = st.sidebar.radio(
    "Outlier handling",
    ["None", "Winsorize (clip to 1st-99th percentile)", "Remove rows outside 1.5 x IQR"],
    index=0,
)

df, report = clean_data(raw, data_key, opt_dupes, opt_impute, opt_ranges, opt_outliers, opt_ids)
num_cols, discrete_cols, cont_cols = column_groups(df)
all_cols = df.columns.tolist()

st.sidebar.divider()
st.sidebar.caption(f"Working with **{len(df):,}** rows x **{df.shape[1]}** columns")

# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
st.title("🌾 Crop Health ML Dashboard")
st.caption("Clean the data, explore it, cluster it, and compare classification models.")

tab_data, tab_viz, tab_corr, tab_cluster, tab_model = st.tabs(
    ["🧹 Data & Cleaning", "📊 Visualizations", "🔥 Correlation", "🧩 Clustering", "🤖 Model Training"]
)

# ------------------------------- Data & cleaning ----------------------------
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", f"{report['rows_before']:,}")
    c2.metric("Rows (clean)", f"{report['rows_after']:,}", f"{report['rows_after'] - report['rows_before']:,}")
    c3.metric("Columns", report["cols_after"], report["cols_after"] - report["cols_before"])
    c4.metric("Missing values (raw)", f"{int(raw.isna().sum().sum()):,}")

    st.subheader("Cleaning report")
    lines = []
    if "duplicates_removed" in report:
        lines.append(f"- Duplicate rows removed: **{report['duplicates_removed']:,}**")
    if "missing_filled" in report:
        total = sum(report["missing_filled"].values())
        lines.append(f"- Missing values filled: **{total:,}**" + (f" ({report['missing_filled']})" if total else ""))
    if "range_clipped" in report:
        if report["range_clipped"]:
            detail = ", ".join(f"{c}: {n:,}" for c, n in report["range_clipped"].items())
            lines.append(f"- Out-of-range values clipped: **{detail}**")
        else:
            lines.append("- Out-of-range values clipped: **0**")
    if report.get("columns_dropped"):
        lines.append(f"- Columns dropped: **{', '.join(report['columns_dropped'])}**")
    lines.append(f"- Outliers: **{report['outliers']}**")
    st.markdown("\n".join(lines))

    left, right = st.columns(2)
    with left:
        st.subheader("Preview")
        st.dataframe(df.head(100), height=320, width="stretch")
    with right:
        st.subheader("Summary statistics")
        st.dataframe(df.describe().T.round(3), height=320, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Column types")
        info = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "unique": df.nunique(),
            "missing": df.isna().sum(),
        })
        st.dataframe(info, height=320, width="stretch")
    with right:
        st.subheader("Skewness of continuous columns")
        skew = df[cont_cols].skew().sort_values()
        fig = px.bar(skew, orientation="h", labels={"value": "skew", "index": ""})
        fig.update_layout(showlegend=False, height=320, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Download")
    if st.button("Prepare cleaned CSV"):
        st.download_button(
            "⬇️ Download cleaned_data.csv",
            df.to_csv(index=False).encode("utf-8"),
            "cleaned_data.csv",
            "text/csv",
        )

# ------------------------------- Visualisations ------------------------------
with tab_viz:
    sample_n = st.slider("Rows plotted (random sample, for speed)", 2000, min(100000, len(df)), min(20000, len(df)), step=1000)
    sdf = take_sample(df, sample_n)

    v_pie, v_hist, v_box, v_scatter, v_bar = st.tabs(
        ["Pie charts", "Histograms", "Box plots", "Scatter plots", "Bar charts"]
    )

    with v_pie:
        pie_cols = st.multiselect(
            "Categorical columns to show",
            discrete_cols,
            default=[c for c in [DEFAULT_TARGET, "Crop_Type"] if c in discrete_cols] or discrete_cols[:2],
        )
        cols = st.columns(max(len(pie_cols), 1))
        for col, name in zip(cols, pie_cols):
            counts = df[name].astype(str).value_counts().reset_index()
            counts.columns = [name, "count"]
            fig = px.pie(counts, names=name, values="count", hole=0.35, title=name)
            col.plotly_chart(fig, width="stretch")

    with v_hist:
        hc1, hc2 = st.columns(2)
        h_col = hc1.selectbox("Column", cont_cols, index=cont_cols.index("NDVI") if "NDVI" in cont_cols else 0)
        h_color = hc2.selectbox("Split by", ["None"] + discrete_cols, index=0)
        fig = px.histogram(
            sdf, x=h_col, nbins=50, marginal="box",
            color=sdf[h_color].astype(str) if h_color != "None" else None,
            barmode="overlay", opacity=0.7,
        )
        st.plotly_chart(fig, width="stretch")

    with v_box:
        bc1, bc2 = st.columns(2)
        b_y = bc1.multiselect(
            "Numeric columns", cont_cols,
            default=[c for c in ["NDVI", "Temperature", "Soil_Moisture"] if c in cont_cols] or cont_cols[:3],
        )
        b_x = bc2.selectbox(
            "Group by", discrete_cols,
            index=discrete_cols.index(DEFAULT_TARGET) if DEFAULT_TARGET in discrete_cols else 0,
            key="box_group",
        )
        if b_y:
            bcols = st.columns(min(len(b_y), 3))
            for i, y in enumerate(b_y):
                fig = px.box(sdf, x=sdf[b_x].astype(str), y=y, color=sdf[b_x].astype(str))
                fig.update_layout(showlegend=False, xaxis_title=b_x, margin=dict(t=30))
                bcols[i % len(bcols)].plotly_chart(fig, width="stretch")

    with v_scatter:
        sc1, sc2, sc3, sc4 = st.columns(4)
        s_x = sc1.selectbox("X", cont_cols, index=cont_cols.index("NDVI") if "NDVI" in cont_cols else 0)
        s_y = sc2.selectbox("Y", cont_cols, index=cont_cols.index("Chlorophyll_Content") if "Chlorophyll_Content" in cont_cols else 1)
        s_c = sc3.selectbox("Color", ["None"] + discrete_cols, index=(["None"] + discrete_cols).index("Crop_Type") if "Crop_Type" in discrete_cols else 0)
        s_n = sc4.slider("Points", 500, 10000, 4000, step=500)
        pdf = take_sample(df, s_n)
        fig = px.scatter(
            pdf, x=s_x, y=s_y,
            color=pdf[s_c].astype(str) if s_c != "None" else None,
            opacity=0.55,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Pearson correlation between {s_x} and {s_y}: **{df[s_x].corr(df[s_y]):.3f}**")

        st.markdown("**Scatter matrix**")
        sm_cols = st.multiselect(
            "Columns", cont_cols,
            default=[c for c in ["NDVI", "SAVI", "Chlorophyll_Content", "Leaf_Area_Index"] if c in cont_cols],
            key="sm_cols",
        )
        if len(sm_cols) >= 2:
            mdf = take_sample(df, 1500)
            fig = px.scatter_matrix(
                mdf, dimensions=sm_cols,
                color=mdf["Crop_Type"].astype(str) if "Crop_Type" in mdf else None,
                opacity=0.5,
            )
            fig.update_traces(diagonal_visible=False, marker=dict(size=3))
            fig.update_layout(height=650)
            st.plotly_chart(fig, width="stretch")

    with v_bar:
        gc1, gc2, gc3 = st.columns(3)
        g_by = gc1.selectbox("Group by", discrete_cols, index=discrete_cols.index("Crop_Type") if "Crop_Type" in discrete_cols else 0, key="bar_by")
        g_val = gc2.selectbox("Average of", cont_cols, index=cont_cols.index("Expected_Yield") if "Expected_Yield" in cont_cols else 0)
        g_split = gc3.selectbox("Split by", ["None"] + discrete_cols, index=0, key="bar_split")
        keys = [g_by] if g_split in ("None", g_by) else [g_by, g_split]
        agg = df.groupby(keys)[g_val].mean().reset_index()
        for k_ in keys:
            agg[k_] = agg[k_].astype(str)
        fig = px.bar(agg, x=g_by, y=g_val, color=g_split if len(keys) == 2 else None, barmode="group")
        st.plotly_chart(fig, width="stretch")

# ------------------------------- Correlation ---------------------------------
with tab_corr:
    cc1, cc2 = st.columns([1, 3])
    method = cc1.radio("Method", ["pearson", "spearman"], horizontal=True)
    annotate = cc1.checkbox("Show values in cells", False)
    corr = compute_corr(df, data_key + str(opt_dupes) + str(opt_impute) + str(opt_ranges) + str(opt_ids) + opt_outliers, method)
    fig = px.imshow(
        corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
        text_auto=".2f" if annotate else False,
    )
    fig.update_layout(height=780, margin=dict(t=20))
    cc2.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Strongest feature pairs")
        pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
        pairs.columns = ["feature_1", "feature_2", "correlation"]
        pairs["abs"] = pairs["correlation"].abs()
        st.dataframe(pairs.sort_values("abs", ascending=False).drop(columns="abs").head(15).round(3), hide_index=True, width="stretch")
    with right:
        tgt = DEFAULT_TARGET if DEFAULT_TARGET in corr.columns else corr.columns[-1]
        st.subheader(f"Correlation with {tgt}")
        t = corr[tgt].drop(tgt).sort_values()
        fig = px.bar(t, orientation="h", labels={"value": "correlation", "index": ""})
        fig.update_layout(showlegend=False, height=520, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

# ------------------------------- Clustering ----------------------------------
with tab_cluster:
    st.write("K-Means groups rows with similar measurements, with no labels used. Features are standardised first.")
    feats = st.multiselect(
        "Features to cluster on", cont_cols,
        default=[c for c in CLUSTER_DEFAULTS if c in cont_cols] or cont_cols[:8],
    )
    kc1, kc2 = st.columns(2)
    k = kc1.slider("Number of clusters (k)", 2, 10, 3)
    n_c = kc2.slider("Rows used (random sample)", 2000, min(50000, len(df)), min(20000, len(df)), step=1000)

    if len(feats) < 2:
        st.info("Pick at least two features.")
    else:
        dk = data_key + str(opt_dupes) + str(opt_impute) + str(opt_ranges) + str(opt_ids) + opt_outliers
        idx, labels, coords, centers, sil = run_kmeans(df, dk, tuple(feats), k, n_c)
        cdf = df.loc[idx].copy()
        cdf["Cluster"] = labels.astype(str)

        m1, m2 = st.columns(2)
        m1.metric("Silhouette score", f"{sil:.3f}", help="1 = well separated, 0 = overlapping, below 0 = misassigned")
        m2.metric("Clusters", k)

        left, right = st.columns(2)
        with left:
            st.subheader("Clusters in 2D (PCA)")
            pc = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": cdf["Cluster"].values})
            pc = pc.sample(min(6000, len(pc)), random_state=SEED)
            fig = px.scatter(pc, x="PC1", y="PC2", color="Cluster", opacity=0.6, category_orders={"Cluster": sorted(pc["Cluster"].unique())})
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Cluster centres (standardised)")
            ctr = pd.DataFrame(centers, columns=feats, index=[f"Cluster {i}" for i in range(k)])
            fig = px.imshow(ctr.T, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto", text_auto=".2f")
            st.plotly_chart(fig, width="stretch")

        left, right = st.columns(2)
        with left:
            st.subheader("Cluster sizes")
            sizes = cdf["Cluster"].value_counts().sort_index().reset_index()
            sizes.columns = ["Cluster", "rows"]
            st.plotly_chart(px.pie(sizes, names="Cluster", values="rows", hole=0.35), width="stretch")
        with right:
            st.subheader("Do clusters line up with a label?")
            lab = st.selectbox("Compare against", discrete_cols, index=discrete_cols.index(DEFAULT_TARGET) if DEFAULT_TARGET in discrete_cols else 0, key="cl_lab")
            ct = pd.crosstab(cdf["Cluster"], cdf[lab].astype(str), normalize="index").reset_index().melt(id_vars="Cluster", var_name=lab, value_name="share")
            fig = px.bar(ct, x="Cluster", y="share", color=lab, barmode="stack")
            st.plotly_chart(fig, width="stretch")

        st.subheader("Cluster profile (mean of each feature, original units)")
        st.dataframe(cdf.groupby("Cluster")[feats].mean().round(3), width="stretch")

        with st.expander("Help me choose k (elbow + silhouette)"):
            if st.button("Run scan for k = 2 to 10"):
                scan = elbow_scan(df, dk, tuple(feats))
                a, b = st.columns(2)
                a.plotly_chart(px.line(scan, x="k", y="inertia", markers=True, title="Elbow (lower is tighter)"), width="stretch")
                b.plotly_chart(px.line(scan, x="k", y="silhouette", markers=True, title="Silhouette (higher is better)"), width="stretch")

# ------------------------------- Model training ------------------------------
with tab_model:
    st.write("Train several classifiers on the same split and compare them. A **majority-class baseline** is always included so you can see whether a model is learning anything real.")

    target = st.selectbox(
        "Target (what to predict)", discrete_cols,
        index=discrete_cols.index(DEFAULT_TARGET) if DEFAULT_TARGET in discrete_cols else 0,
    )
    feature_options = [c for c in all_cols if c != target]
    features = st.multiselect("Features", feature_options, default=feature_options)

    s1, s2, s3 = st.columns(3)
    test_size = s1.slider("Test set share", 0.1, 0.4, 0.2, step=0.05)
    train_cap = s2.slider("Max training rows", 5000, max(len(df), 5001), min(50000, len(df)), step=5000,
                          help="Lower is faster. Raise it for the final run.")
    balanced = s3.checkbox("Balance class weights", True, help="Penalises mistakes on the minority class more.")

    model_names = st.multiselect(
        "Models",
        ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"],
        default=["Logistic Regression", "Decision Tree", "Random Forest"],
    )
    with st.expander("Hyperparameters"):
        h1, h2, h3 = st.columns(3)
        lr_C = h1.number_input("Logistic Regression: C", 0.001, 100.0, 1.0)
        dt_depth = h2.slider("Decision Tree: max depth", 2, 30, 6)
        rf_trees = h3.slider("Random Forest: trees", 20, 400, 100, step=20)
        rf_depth = h3.slider("Random Forest: max depth", 2, 30, 12)

    if st.button("🚀 Train and compare", type="primary", disabled=not (features and model_names)):
        cw = "balanced" if balanced else None
        X = pd.get_dummies(df[features], drop_first=False)
        enc = LabelEncoder().fit(df[target])
        y = pd.Series(enc.transform(df[target]), index=df.index)
        classes = [str(c) for c in enc.classes_]
        binary = len(classes) == 2

        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
        if len(Xtr) > train_cap:
            Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=train_cap, stratify=ytr, random_state=SEED)

        zoo = {
            "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=lr_C, max_iter=1000, class_weight=cw)),
            "Decision Tree": DecisionTreeClassifier(max_depth=dt_depth, class_weight=cw, random_state=SEED),
            "Random Forest": RandomForestClassifier(n_estimators=rf_trees, max_depth=rf_depth, class_weight=cw, n_jobs=-1, random_state=SEED),
            "Gradient Boosting": HistGradientBoostingClassifier(class_weight=cw, random_state=SEED),
        }
        run = ["Baseline (majority class)"] + model_names

        rows, cms, rocs, imps, reports = [], {}, {}, {}, {}
        progress = st.progress(0.0, text="Training...")
        for i, name in enumerate(run):
            progress.progress(i / len(run), text=f"Training {name}...")
            model = zoo[name]
            t0 = time.time()
            model.fit(Xtr, ytr)
            secs = time.time() - t0
            pred = model.predict(Xte)
            proba = model.predict_proba(Xte)
            avg = "binary" if binary else "weighted"
            try:
                auc = roc_auc_score(yte, proba[:, 1]) if binary else roc_auc_score(yte, proba, multi_class="ovr", average="macro")
            except ValueError:
                auc = np.nan
            rows.append({
                "Model": name,
                "Accuracy": accuracy_score(yte, pred),
                "Balanced accuracy": balanced_accuracy_score(yte, pred),
                "Precision": precision_score(yte, pred, average=avg, zero_division=0),
                "Recall": recall_score(yte, pred, average=avg, zero_division=0),
                "F1": f1_score(yte, pred, average=avg, zero_division=0),
                "ROC AUC": auc,
                "Train time (s)": secs,
            })
            cms[name] = confusion_matrix(yte, pred)
            reports[name] = classification_report(yte, pred, target_names=classes, zero_division=0)
            if binary:
                fpr, tpr, _ = roc_curve(yte, proba[:, 1])
                rocs[name] = (fpr, tpr)
            est = model[-1] if hasattr(model, "steps") else model
            if hasattr(est, "feature_importances_"):
                imps[name] = pd.Series(est.feature_importances_, index=X.columns)
            elif hasattr(est, "coef_"):
                imps[name] = pd.Series(np.abs(est.coef_).mean(axis=0), index=X.columns)
        progress.empty()

        st.session_state["results"] = dict(
            table=pd.DataFrame(rows), cms=cms, rocs=rocs, imps=imps, reports=reports,
            classes=classes, binary=binary, target=target,
            train_rows=len(Xtr), test_rows=len(Xte), n_features=X.shape[1],
            majority_share=float(yte.value_counts(normalize=True).max()),
        )

    res = st.session_state.get("results")
    if res:
        table = res["table"]
        st.divider()
        st.subheader(f"Results for target: {res['target']}")
        st.caption(
            f"Trained on {res['train_rows']:,} rows, tested on {res['test_rows']:,} rows, "
            f"{res['n_features']} features after encoding. Classes: {', '.join(res['classes'])}."
        )

        base = table.iloc[0]
        real = table.iloc[1:]
        best = real.sort_values("F1", ascending=False).iloc[0]
        beats = (
            (real["Balanced accuracy"].max() - base["Balanced accuracy"] > 0.02)
            or (real["ROC AUC"].max() - 0.5 > 0.02 if real["ROC AUC"].notna().any() else False)
        )
        if beats:
            st.success(f"Best model by F1: **{best['Model']}** (F1 {best['F1']:.3f}, balanced accuracy {best['Balanced accuracy']:.3f}).")
        else:
            st.warning(
                "**No model is meaningfully better than guessing.** "
                f"Accuracy sits at the majority-class share ({res['majority_share']:.1%}), balanced accuracy is about "
                f"{real['Balanced accuracy'].max():.2f} and ROC AUC is about {real['ROC AUC'].max():.2f} (0.50 = coin flip). "
                "This means the selected features carry almost no signal for this target. "
                "Tuning will not fix that; the fix has to come from the data (see the README)."
            )

        fmt = {c: "{:.3f}" for c in table.columns if c not in ("Model", "Train time (s)")}
        fmt["Train time (s)"] = "{:.1f}"
        st.dataframe(table.style.format(fmt, na_rep="n/a"), hide_index=True, width="stretch")

        metrics = ["Accuracy", "Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC"]
        long = table.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1], title="Model comparison")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Confusion matrices")
        norm = st.checkbox("Normalise rows (show recall per class)", False)
        names = list(res["cms"].keys())
        grid = st.columns(2)
        for i, name in enumerate(names):
            cm = res["cms"][name].astype(float)
            if norm:
                cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
            fig = px.imshow(
                cm, x=res["classes"], y=res["classes"], text_auto=".2f" if norm else True,
                color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual", color=""),
                title=name,
            )
            fig.update_layout(coloraxis_showscale=False, margin=dict(t=50))
            grid[i % 2].plotly_chart(fig, width="stretch")

        if res["binary"]:
            st.subheader("ROC curves")
            fig = go.Figure()
            for name, (fpr, tpr) in res["rocs"].items():
                auc_ = table.loc[table["Model"] == name, "ROC AUC"].iloc[0]
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc_:.3f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance"))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=480)
            st.plotly_chart(fig, width="stretch")

        if res["imps"]:
            st.subheader("Feature importance")
            pick = st.selectbox("Model", list(res["imps"].keys()))
            imp = res["imps"][pick].sort_values().tail(15)
            fig = px.bar(imp, orientation="h", labels={"value": "importance", "index": ""})
            fig.update_layout(showlegend=False, height=460)
            st.plotly_chart(fig, width="stretch")
            st.caption("Tree models: impurity-based importance. Logistic Regression: mean absolute coefficient on standardised features.")

        with st.expander("Detailed classification reports"):
            for name, txt in res["reports"].items():
                st.markdown(f"**{name}**")
                st.code(txt)
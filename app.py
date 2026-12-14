"""Student Performance Prediction — Streamlit app (UCI Student Performance dataset)."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ───────────────────────── Palette ─────────────────────────
LIGHT, SLATE, ORANGE, YELLOW, INK = "#EFF1F0", "#636B7B", "#FF7A2D", "#FFC63E", "#121713"
CLASS_COLORS = {"Low": ORANGE, "Medium": YELLOW, "High": INK}
CLASS_ORDER = ["Low", "Medium", "High"]

st.set_page_config(page_title="Student Performance", page_icon="🎓", layout="wide")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
.stApp {{ background: {LIGHT}; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; font-weight: 800; color: {INK}; }}

[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: {LIGHT}; }}
[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {INK}; }}
[data-testid="stSidebar"] hr {{ border-color: #2a302b; }}

/* hero */
.hero {{ position: relative; overflow: hidden; background: {INK}; color: {LIGHT};
  border-radius: 28px; padding: 2.4rem 2.6rem; margin-bottom: 1.4rem; min-height: 190px; }}
.hero .ht {{ color: {LIGHT}; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; margin: 0 0 .8rem; }}
.hero .ht span {{ color: {ORANGE}; }}
.hero p {{ color: #b8bdc7 !important; max-width: 560px; margin: 0; font-size: 1rem; }}
.hero .shape {{ position: absolute; }}
.hero .s1 {{ right: -40px; top: -40px; width: 170px; height: 170px; border-radius: 50%; background: {ORANGE}; }}
.hero .s2 {{ right: 120px; top: 30px; width: 110px; height: 110px; border-radius: 0 110px 0 0; background: {YELLOW}; }}
.hero .s3 {{ right: 20px; bottom: -50px; width: 150px; height: 150px; border-radius: 150px 0 0 0; background: {SLATE}; }}
.hero .s4 {{ right: 190px; bottom: 20px; width: 70px; height: 70px; border-radius: 50%; border: 18px solid {ORANGE}; }}

/* cards */
.card {{ background: #fff; border-radius: 22px; padding: 1.15rem 1.3rem; box-shadow: 0 2px 10px rgba(18,23,19,.05); height: 100%; }}
.card.dark {{ background: {INK}; color: {LIGHT}; }}
.card .lbl {{ color: {SLATE}; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }}
.card.dark .lbl {{ color: #9aa1ad; }}
.card .val {{ font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin-top: .15rem; }}
.card .val.o {{ color: {ORANGE}; }}
.card .sub {{ color: {SLATE}; font-size: .85rem; margin-top: .1rem; }}
.card.dark .sub {{ color: #9aa1ad; }}

.pill {{ display:inline-block; padding: .35rem 1rem; border-radius: 999px; font-weight: 800; font-size: 1.4rem; }}
.pill.Low {{ background: {ORANGE}; color: {INK}; }}
.pill.Medium {{ background: {YELLOW}; color: {INK}; }}
.pill.High {{ background: {INK}; color: {LIGHT}; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; background: transparent; }}
.stTabs button[role="tab"] {{ background: #fff; border-radius: 999px; padding: .5rem 1.3rem; font-weight: 600; height: auto; margin-right: 6px; }}
.stTabs button[role="tab"][aria-selected="true"] {{ background: {INK}; }}
.stTabs button[role="tab"][aria-selected="true"] p {{ color: {LIGHT} !important; }}
[class*="st-key-chart"] {{ background: #fff; border: 0 !important; border-radius: 22px; box-shadow: 0 2px 10px rgba(18,23,19,.05); padding: .6rem; }}
div[data-testid="stForm"] {{ border-radius: 22px; background:#fff; border: 0; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

.stButton > button, .stFormSubmitButton > button {{ background: {INK}; color: {LIGHT}; border: 0; border-radius: 999px; padding: .6rem 1.6rem; font-weight: 700; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ background: {ORANGE}; color: {INK}; }}
[data-testid="stExpander"] {{ background:#fff; border-radius: 18px; border: 0; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def card(label, value, sub="", dark=False, orange=False):
    cls = "card dark" if dark else "card"
    vcls = "val o" if orange else "val"
    return f'<div class="{cls}"><div class="lbl">{label}</div><div class="{vcls}">{value}</div><div class="sub">{sub}</div></div>'


def style_fig(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK),
        margin=dict(l=10, r=10, t=40, b=10), title_font=dict(size=15),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="#dfe2e1", zeroline=False)
    fig.update_yaxes(gridcolor="#dfe2e1", zeroline=False)
    return fig


_n = [0]


def show(fig):
    _n[0] += 1
    with st.container(border=True, key=f"chart{_n[0]}"):
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ───────────────────────── Data ─────────────────────────
FILES = {"Mathematics": "student-mat", "Portuguese": "student-por"}
JOBS = {"at_home": 0, "health": 1, "other": 2, "services": 3, "teacher": 4}
YES_NO = {"no": 0, "yes": 1}
ENCODING = {
    "school": {"GP": 0, "MS": 1}, "sex": {"F": 0, "M": 1}, "address": {"R": 0, "U": 1},
    "famsize": {"GT3": 0, "LE3": 1}, "Pstatus": {"A": 0, "T": 1},
    "Mjob": JOBS, "Fjob": JOBS,
    "reason": {"course": 0, "home": 1, "other": 2, "reputation": 3},
    "guardian": {"father": 0, "mother": 1, "other": 2},
    **{c: YES_NO for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]},
}


def read_table(path_or_file):
    name = getattr(path_or_file, "name", str(path_or_file))
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_file)
    df = pd.read_csv(path_or_file, sep=None, engine="python")  # auto-detects ; or ,
    return df


@st.cache_data(show_spinner=False)
def load_local(stem: str):
    here = Path(__file__).parent
    for folder in (here, here / "data"):
        for ext in (".xlsx", ".csv"):
            p = folder / f"{stem}{ext}"
            if p.exists():
                return read_table(p)
    return None


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col, mp in ENCODING.items():
        if col in df and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(mp)
    df = df.dropna()
    df["performance"] = pd.cut(df["G3"], bins=[-1, 9, 14, 20], labels=CLASS_ORDER)
    return df


# ───────────────────────── Models ─────────────────────────
CLUSTER_FEATURES = ["age", "studytime", "failures", "absences", "traveltime", "famrel",
                    "freetime", "goout", "Dalc", "Walc", "health", "G1", "G2"]


@st.cache_resource(show_spinner="Training models…")
def train_all(df: pd.DataFrame):
    out = {}
    # ---- Regression (target G3)
    X = df.drop(columns=["G3", "performance"]); y = df["G3"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    kf = KFold(5, shuffle=True, random_state=42)
    regs = {"Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)}
    rows = []
    for n, m in regs.items():
        cv = cross_val_score(m, Xtr, ytr, cv=kf, scoring="r2").mean()
        m.fit(Xtr, ytr); p = m.predict(Xte)
        rows.append({"Model": n, "CV R²": cv, "MAE": mean_absolute_error(yte, p),
                     "RMSE": np.sqrt(mean_squared_error(yte, p)), "R²": r2_score(yte, p)})
    out["reg_table"] = pd.DataFrame(rows).sort_values("CV R²", ascending=False).reset_index(drop=True)
    out["reg_models"] = regs
    out["reg_cols"] = list(X.columns)
    out["reg_test"] = (yte.to_numpy(), regs["Random Forest"].predict(Xte))
    out["reg_importance"] = pd.Series(regs["Random Forest"].feature_importances_, index=X.columns).sort_values(ascending=False)

    # ---- Classification (Low / Medium / High)
    x = df.drop(columns=["G3", "performance"]); yc = df["performance"].astype(str)
    xtr, xte, ytr, yte = train_test_split(x, yc, test_size=0.2, random_state=42, stratify=yc)
    sc = StandardScaler().fit(xtr)
    xtr_s, xte_s = sc.transform(xtr), sc.transform(xte)
    clfs = {
        "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
        "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=5), True),
        "Support Vector Machine": (SVC(kernel="rbf", random_state=42), True),
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=42), True),
    }
    rows, preds = [], {}
    for n, (m, scaled) in clfs.items():
        m.fit(xtr_s if scaled else xtr, ytr)
        p = m.predict(xte_s if scaled else xte); preds[n] = p
        rows.append({"Model": n, "Accuracy": accuracy_score(yte, p),
                     "Precision": precision_score(yte, p, average="macro", zero_division=0),
                     "Recall": recall_score(yte, p, average="macro", zero_division=0),
                     "F1": f1_score(yte, p, average="macro", zero_division=0)})
    out["cls_table"] = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    best = out["cls_table"].loc[0, "Model"]
    out["cls_best"] = best
    out["cls_cm"] = confusion_matrix(yte, preds[best], labels=CLASS_ORDER)
    out["cls_importance"] = pd.Series(clfs["Random Forest"][0].feature_importances_, index=x.columns).sort_values(ascending=False)
    out["baseline"] = yte.value_counts(normalize=True).max()

    # production classifiers for the Predict tab: with and without G1/G2
    out["clf_with"] = RandomForestClassifier(n_estimators=200, random_state=42).fit(x, yc)
    xn = x.drop(columns=["G1", "G2"])
    out["clf_without"] = RandomForestClassifier(n_estimators=200, random_state=42).fit(xn, yc)
    xtr_n, xte_n = xtr.drop(columns=["G1", "G2"]), xte.drop(columns=["G1", "G2"])
    rf_no = RandomForestClassifier(n_estimators=100, random_state=42).fit(xtr_n, ytr)
    out["acc_no_grades"] = accuracy_score(yte, rf_no.predict(xte_n))
    out["acc_with_grades"] = out["cls_table"].set_index("Model").loc["Random Forest", "Accuracy"]
    out["no_grades_importance"] = pd.Series(rf_no.feature_importances_, index=xtr_n.columns).sort_values(ascending=False)
    out["x_cols"] = list(x.columns)
    # final regressor on all data for the Predict tab
    out["reg_final"] = RandomForestRegressor(n_estimators=200, random_state=42).fit(X, y)
    out["reg_final_no"] = RandomForestRegressor(n_estimators=200, random_state=42).fit(X.drop(columns=["G1", "G2"]), y)

    # ---- Clustering
    sc2 = StandardScaler(); Z = sc2.fit_transform(df[CLUSTER_FEATURES])
    sil = {k: silhouette_score(Z, KMeans(k, random_state=42, n_init=10).fit_predict(Z)) for k in range(2, 7)}
    labels = KMeans(2, random_state=42, n_init=10).fit_predict(Z)
    pc = PCA(2).fit_transform(Z)
    out["sil"], out["labels"], out["pca"] = sil, labels, pc
    return out


# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown(f"<h2 style='color:{LIGHT};margin-bottom:0'>🎓 Student<br><span style='color:{ORANGE}'>Performance</span></h2>", unsafe_allow_html=True)
    st.caption("UCI Student Performance dataset")
    st.divider()
    subject = st.radio("Subject", list(FILES), index=0)
    st.divider()
    st.caption("Data files")
    raw = load_local(FILES[subject])
    if raw is None:
        up = st.file_uploader(f"Upload {FILES[subject]}.xlsx / .csv", type=["xlsx", "csv"], key=subject)
        if up is not None:
            raw = read_table(up)
    else:
        st.markdown(f"<span style='color:{YELLOW}'>●</span> {FILES[subject]} loaded", unsafe_allow_html=True)

if raw is None:
    st.markdown(f'<div class="hero"><h1>Student <span>Performance</span></h1><p>Place <code>student-mat.xlsx</code> and <code>student-por.xlsx</code> next to <code>app.py</code> (or in a <code>data/</code> folder), or upload the file from the sidebar to begin.</p><div class="shape s1"></div><div class="shape s2"></div><div class="shape s3"></div></div>', unsafe_allow_html=True)
    st.stop()

df = preprocess(raw)
M = train_all(df)

# ───────────────────────── Hero ─────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="ht">Spot students who need<br><span>support</span> — early.</div>
  <p>Predict the final grade (G3), classify students as Low / Medium / High, see what drives performance and group similar students. Subject: <b>{subject}</b>.</p>
  <div class="shape s1"></div><div class="shape s2"></div><div class="shape s3"></div><div class="shape s4"></div>
</div>""", unsafe_allow_html=True)

tab_over, tab_explore, tab_pred, tab_models, tab_feat, tab_clu = st.tabs(
    ["Overview", "Explore", "Predict", "Models", "Key factors", "Clusters"])

# ───────────────────────── Overview ─────────────────────────
with tab_over:
    counts = df["performance"].value_counts()
    c = st.columns(4)
    c[0].markdown(card("Students", f"{len(df):,}", f"{df.shape[1]-2} input features", dark=True), unsafe_allow_html=True)
    c[1].markdown(card("Mean final grade", f"{df['G3'].mean():.1f}", "out of 20", orange=True), unsafe_allow_html=True)
    c[2].markdown(card("Low performers", f"{counts.get('Low', 0)/len(df):.0%}", "G3 ≤ 9"), unsafe_allow_html=True)
    c[3].markdown(card("High performers", f"{counts.get('High', 0)/len(df):.0%}", "G3 ≥ 15"), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns([3, 2])
    with a:
        fig = px.histogram(df, x="G3", nbins=21, color_discrete_sequence=[ORANGE], title="Distribution of final grade (G3)")
        fig.update_traces(marker_line_color=INK, marker_line_width=0)
        fig.update_layout(bargap=0.08, xaxis_title="G3", yaxis_title="Students")
        show(style_fig(fig))
    with b:
        fig = go.Figure(go.Pie(labels=CLASS_ORDER, values=[counts.get(k, 0) for k in CLASS_ORDER], hole=.62,
                               marker=dict(colors=[CLASS_COLORS[k] for k in CLASS_ORDER]), sort=False, textinfo="percent"))
        fig.update_layout(title="Performance classes")
        show(style_fig(fig))
    with st.expander("Preview the data"):
        st.dataframe(raw.head(50), width="stretch")

# ───────────────────────── Explore ─────────────────────────
with tab_explore:
    a, b = st.columns(2)
    with a:
        g = df.groupby("studytime")["G3"].mean().reset_index()
        fig = px.bar(g, x="studytime", y="G3", color_discrete_sequence=[YELLOW], title="Mean G3 by study time (1 = <2h … 4 = >10h)")
        fig.update_traces(marker_line_color=INK, marker_line_width=1.5, text=g["G3"].round(1), textposition="outside")
        show(style_fig(fig))
    with b:
        fig = px.scatter(df, x="absences", y="G3", color="performance", category_orders={"performance": CLASS_ORDER},
                         color_discrete_map=CLASS_COLORS, opacity=.8, title="Absences vs G3")
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="#fff")))
        show(style_fig(fig))
    a, b = st.columns(2)
    with a:
        corr = df.drop(columns=["performance"]).corr()["G3"].drop("G3").sort_values()
        top = pd.concat([corr.head(5), corr.tail(5)])
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                               marker_color=[ORANGE if v < 0 else INK for v in top.values]))
        fig.update_layout(title="Strongest correlations with G3", xaxis_title="Pearson r")
        show(style_fig(fig))
    with b:
        main = ["studytime", "failures", "absences", "G1", "G2", "G3"]
        fig = px.imshow(df[main].corr(), text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale=[[0, ORANGE], [.5, LIGHT], [1, INK]], title="Correlation heatmap")
        show(style_fig(fig))

# ───────────────────────── Predict ─────────────────────────
INPUTS = {  # col: (label, kind, options/range)
    "G1": ("First period grade (G1)", "num", (0, 20)),
    "G2": ("Second period grade (G2)", "num", (0, 20)),
    "studytime": ("Weekly study time", "cat", {"< 2 h": 1, "2–5 h": 2, "5–10 h": 3, "> 10 h": 4}),
    "failures": ("Past class failures", "num", (0, 3)),
    "absences": ("Absences", "num", (0, 93)),
    "higher": ("Wants higher education", "cat", {"Yes": 1, "No": 0}),
    "age": ("Age", "num", (15, 22)),
    "sex": ("Sex", "cat", {"Female": 0, "Male": 1}),
    "Medu": ("Mother's education (0–4)", "num", (0, 4)),
    "Fedu": ("Father's education (0–4)", "num", (0, 4)),
    "famrel": ("Family relationship quality (1–5)", "num", (1, 5)),
    "freetime": ("Free time after school (1–5)", "num", (1, 5)),
    "goout": ("Going out with friends (1–5)", "num", (1, 5)),
    "Dalc": ("Workday alcohol (1–5)", "num", (1, 5)),
    "Walc": ("Weekend alcohol (1–5)", "num", (1, 5)),
    "health": ("Health status (1–5)", "num", (1, 5)),
    "traveltime": ("Travel time to school (1–4)", "num", (1, 4)),
    "schoolsup": ("Extra school support", "cat", {"Yes": 1, "No": 0}),
    "famsup": ("Family educational support", "cat", {"Yes": 1, "No": 0}),
    "paid": ("Paid extra classes", "cat", {"Yes": 1, "No": 0}),
    "activities": ("Extra-curricular activities", "cat", {"Yes": 1, "No": 0}),
    "internet": ("Internet at home", "cat", {"Yes": 1, "No": 0}),
    "romantic": ("In a relationship", "cat", {"Yes": 1, "No": 0}),
}
KEY = ["G1", "G2", "studytime", "failures", "absences", "higher"]

with tab_pred:
    st.markdown("#### Try a student")
    use_grades = st.toggle("Use period grades (G1, G2)", value=True,
                           help="G1/G2 are very strong predictors. Turn off to predict from habits and background only — the early-warning case.")
    if use_grades:
        st.caption(f"Classifier accuracy with grades: **{M['acc_with_grades']:.0%}**")
    else:
        st.caption(f"Without grades the classifier is **{M['acc_no_grades']:.0%}** accurate "
                   f"(always guessing the biggest class: {M['baseline']:.0%}).")

    defaults = df[M["x_cols"]].median()
    mode = df[M["x_cols"]].mode().iloc[0]

    def widget(col, key):
        label, kind, spec = INPUTS[col]
        if kind == "num":
            lo, hi = spec
            dv = int(np.clip(round(defaults[col]), lo, hi))
            return st.slider(label, lo, hi, dv, key=key)
        names = list(spec)
        dv = int(mode[col]); idx = list(spec.values()).index(dv) if dv in spec.values() else 0
        return spec[st.selectbox(label, names, index=idx, key=key)]

    with st.form("predict"):
        vals = {}
        cols = st.columns(3)
        keys = [k for k in KEY if use_grades or k not in ("G1", "G2")]
        for i, k in enumerate(keys):
            with cols[i % 3]:
                vals[k] = widget(k, f"{subject}_{k}")
        with st.expander("More student details (optional)"):
            cols = st.columns(3)
            rest = [k for k in INPUTS if k not in KEY]
            for i, k in enumerate(rest):
                with cols[i % 3]:
                    vals[k] = widget(k, f"{subject}_{k}")
        go_btn = st.form_submit_button("Predict performance")

    if go_btn:
        row = pd.DataFrame([{c: vals.get(c, defaults[c]) for c in M["x_cols"]}])
        if use_grades:
            clf, reg = M["clf_with"], M["reg_final"]
        else:
            row = row.drop(columns=["G1", "G2"]); clf, reg = M["clf_without"], M["reg_final_no"]
        proba = pd.Series(clf.predict_proba(row)[0], index=clf.classes_).reindex(CLASS_ORDER).fillna(0)
        label = proba.idxmax()
        grade = float(np.clip(reg.predict(row)[0], 0, 20))
        a, b, c = st.columns([1.2, 1, 2])
        a.markdown(card("Predicted class", f'<span class="pill {label}">{label}</span>', f"{proba.max():.0%} confidence"), unsafe_allow_html=True)
        b.markdown(card("Predicted G3", f"{grade:.1f}", "out of 20", dark=True, orange=True), unsafe_allow_html=True)
        with c:
            fig = go.Figure(go.Bar(x=proba.values, y=proba.index, orientation="h",
                                   marker_color=[CLASS_COLORS[k] for k in proba.index],
                                   text=[f"{v:.0%}" for v in proba.values], textposition="outside"))
            fig.update_layout(title="Class probabilities", xaxis=dict(range=[0, 1.1], tickformat=".0%"), yaxis=dict(autorange="reversed"))
            show(style_fig(fig, 200))
        if label == "Low":
            st.info("This student may benefit from extra support.", icon="🟠")

# ───────────────────────── Models ─────────────────────────
with tab_models:
    a, b = st.columns(2)
    with a:
        st.markdown("##### Regression — predict G3")
        t = M["reg_table"]
        st.dataframe(t.style.format({c: "{:.3f}" for c in t.columns[1:]}), width="stretch", hide_index=True)
        fig = px.bar(t, x="Model", y="CV R²", color_discrete_sequence=[ORANGE], title="Cross-validation R²")
        show(style_fig(fig, 300))
    with b:
        st.markdown("##### Classification — Low / Medium / High")
        t = M["cls_table"]
        st.dataframe(t.style.format({c: "{:.3f}" for c in t.columns[1:]}), width="stretch", hide_index=True)
        fig = px.bar(t, x="Model", y="Accuracy", color_discrete_sequence=[INK], title="Test accuracy")
        show(style_fig(fig, 300))
    a, b = st.columns(2)
    with a:
        yt, yp = M["reg_test"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=yt, y=yp, mode="markers", marker=dict(color=ORANGE, size=9, line=dict(width=1, color="#fff")), name="Students"))
        fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", line=dict(color=INK, dash="dash"), name="Perfect"))
        fig.update_layout(title="Random Forest: actual vs predicted G3", xaxis_title="Actual", yaxis_title="Predicted")
        show(style_fig(fig))
    with b:
        fig = px.imshow(M["cls_cm"], x=CLASS_ORDER, y=CLASS_ORDER, text_auto=True,
                        color_continuous_scale=[[0, LIGHT], [1, ORANGE]],
                        title=f"Confusion matrix — {M['cls_best']}", labels=dict(x="Predicted", y="Actual"))
        fig.update_coloraxes(showscale=False)
        show(style_fig(fig))

# ───────────────────────── Key factors ─────────────────────────
with tab_feat:
    def imp_chart(s, title, color):
        s = s.head(8).sort_values()
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=color))
        fig.update_layout(title=title, xaxis_title="Importance")
        return style_fig(fig, 340)
    a, b = st.columns(2)
    with a: show(imp_chart(M["reg_importance"], "Regression (G3) — top 8 features", ORANGE))
    with b: show(imp_chart(M["cls_importance"], "Classification — top 8 features", INK))
    show(imp_chart(M["no_grades_importance"], "Classification without G1/G2 — top 8 features", YELLOW))
    st.markdown(card("Why it matters", f"{M['acc_with_grades']:.0%} → {M['acc_no_grades']:.0%}",
                     "Random Forest accuracy drops when G1/G2 are removed — earlier grades carry most of the signal.", dark=True), unsafe_allow_html=True)

# ───────────────────────── Clusters ─────────────────────────
with tab_clu:
    a, b = st.columns([2, 3])
    with a:
        s = pd.Series(M["sil"]).rename_axis("K").reset_index(name="Silhouette")
        fig = px.line(s, x="K", y="Silhouette", markers=True, title="Silhouette score by K")
        fig.update_traces(line_color=INK, marker=dict(color=ORANGE, size=11))
        show(style_fig(fig, 340))
    with b:
        pc = pd.DataFrame(M["pca"], columns=["PCA 1", "PCA 2"]); pc["Cluster"] = (M["labels"] + 1).astype(str)
        fig = px.scatter(pc, x="PCA 1", y="PCA 2", color="Cluster", color_discrete_sequence=[ORANGE, INK], opacity=.85,
                         title=f"K-Means (K = 2) in PCA space — silhouette {M['sil'][2]:.2f}")
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="#fff")))
        show(style_fig(fig, 340))
    prof = df[["G1", "G2", "G3", "studytime", "failures", "absences"]].copy()
    prof["Cluster"] = (M["labels"] + 1)
    summary = prof.groupby("Cluster").mean().round(2)
    summary.insert(0, "Students", prof["Cluster"].value_counts().sort_index())
    st.markdown("##### Cluster profiles")
    st.dataframe(summary, width="stretch")

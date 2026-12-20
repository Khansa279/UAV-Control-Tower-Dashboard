"""
The Control Tower - UAV Cyber-Physical Security Analysis
Interactive Data Visualization dashboard (Streamlit + Plotly)
Dataset: Hassler, Mughal & Ismail (2023), IEEE DataPort - cleaned network capture.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="The Control Tower | UAV Security", page_icon="📡",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------------
BG, PANEL, LINE, TEXT, MUTED = "#0A141C", "#0F1E2A", "#1F3445", "#DCE7EE", "#8AA1B1"
NORMAL, DOS, REPLAY = "#5CC8F2", "#FF5B45", "#F2B33D"
ORDER = ["Normal", "DoS", "Replay"]
CMAP = {"Normal": NORMAL, "DoS": DOS, "Replay": REPLAY}
SEQ = [[0, "#0F2230"], [0.5, "#2E7FA8"], [1, "#F2B33D"]]
DIV = [[0, NORMAL], [0.5, "#101E29"], [1, DOS]]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Barlow', sans-serif; }}
.block-container {{ padding-top: 1.2rem; max-width: 1480px; }}
footer {{ visibility: hidden; }}
h1,h2,h3,h4 {{ font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: .2px; }}
.hero {{ position: relative; overflow: hidden; border: 1px solid {LINE}; background: #0C1A25;
  padding: 30px 38px 26px; margin-bottom: 14px; }}
.hero:before {{ content:""; position:absolute; right:-150px; top:-190px; width:560px; height:560px; border-radius:50%;
  background: repeating-radial-gradient(circle at center, transparent 0 55px, rgba(92,200,242,.17) 55px 56px); }}
.hero:after {{ content:""; position:absolute; right:-150px; top:-190px; width:560px; height:560px; border-radius:50%;
  background: conic-gradient(from 0deg, rgba(92,200,242,.30), transparent 20%); animation: sweep 10s linear infinite; }}
@keyframes sweep {{ to {{ transform: rotate(360deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .hero:after {{ animation: none; }} }}
.blip {{ position:absolute; width:11px; height:11px; border-radius:50%; z-index:2; }}
.hero h1 {{ position:relative; z-index:3; font-size: 3.1rem; line-height: 1.02; margin: 0 0 6px; color: #F3F8FB; font-weight: 700; }}
.hero .sub {{ position:relative; z-index:3; font-size: 1.28rem; color: {NORMAL}; margin: 0 0 14px; font-family:'Barlow Condensed'; font-weight:500; }}
.hero .meta {{ position:relative; z-index:3; color: {MUTED}; font-size: .95rem; max-width: 760px; line-height: 1.5; }}
.kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-top: 3px solid {NORMAL}; padding: 12px 16px 10px; height: 100%; }}
.kl {{ color: {MUTED}; font-size: .86rem; }}
.kv {{ font-family:'Barlow Condensed'; font-size: 2.15rem; font-weight: 600; color: #F3F8FB; line-height: 1.15; }}
.ks {{ color: {MUTED}; font-size: .8rem; }}
.note {{ border-left: 3px solid {NORMAL}; background: {PANEL}; padding: 10px 16px; margin: 6px 0 10px; font-size: .96rem; line-height: 1.5; }}
.note b {{ color: #F3F8FB; }}
.sec {{ margin: 18px 0 0 !important; padding: 0 !important; font-size: 1.75rem !important; color: #F3F8FB; }}
.rq {{ color: {MUTED}; font-size: .9rem; margin: 0 0 8px; }}
button[data-baseweb="tab"] {{ font-family:'Barlow Condensed'; font-size: 1.12rem; font-weight: 600; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.stDownloadButton button {{ border-radius: 0; }}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
DATA = Path(__file__).parent / "data" / "UAV_Network_Final_Clean.csv"
CONT = ["frame.len", "wlan.duration", "ip.len", "udp.length", "data.len",
        "time_since_last_packet", "wlan.seq", "ip.id"]
SESSION_FEATS = ["wlan.seq", "ip.id", "tcp.seq_raw", "tcp.srcport", "data.data"]
FN = {"frame.len": "Frame length", "wlan.duration": "Wi-Fi duration", "ip.len": "IP length",
      "udp.length": "UDP length", "data.len": "Payload length",
      "time_since_last_packet": "Inter-packet gap (s)", "wlan.seq": "Wi-Fi sequence no.",
      "ip.id": "IP identification", "wlan.fc.subtype": "Frame subtype", "wlan.fc.type": "Frame type",
      "frame.protocols": "Protocol stack code"}
nm = lambda f: FN.get(f, f)
FRAME = {(0, 0): "Association Req", (0, 1): "Association Resp", (0, 2): "Reassociation Req",
         (0, 3): "Reassociation Resp", (0, 4): "Probe Request", (0, 5): "Probe Response",
         (0, 8): "Beacon", (0, 11): "Authentication", (0, 12): "Deauthentication",
         (2, 0): "Data", (2, 4): "Null", (2, 8): "QoS Data", (2, 12): "QoS Null"}


@st.cache_data(show_spinner="Loading UAV network capture...")
def load():
    d = pd.read_csv(DATA)
    feats = [c for c in d.columns if c != "class"]
    d["Class"] = d["class"].map({"benign": "Normal", "DoS attack": "DoS", "Replay": "Replay"})
    d["Layer"] = d["wlan.fc.type"].map({0: "Management", 2: "Data"}).fillna("Other")
    d["Frame"] = [FRAME.get((t, s), f"type{t}/sub{s}") for t, s in zip(d["wlan.fc.type"], d["wlan.fc.subtype"])]
    d["t_elapsed"] = d.groupby("Class")["time_since_last_packet"].cumsum()
    return d, feats


df, FEATS = load()
CATS = [f for f in FEATS if f not in CONT and df[f].nunique() <= 30]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style(fig, title=None, h=420):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Barlow, sans-serif", color=TEXT, size=13),
                      margin=dict(l=10, r=10, t=54 if title else 18, b=10),
                      legend=dict(orientation="h", y=-0.16, title=None),
                      colorway=[NORMAL, DOS, REPLAY])
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=19, family="Barlow Condensed, sans-serif")))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    return fig


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(d, **kw):
    try:
        st.dataframe(d, width="stretch", **kw)
    except TypeError:
        st.dataframe(d, use_container_width=True, **kw)


def heat(z, x, y, scale, title, zmid=None, h=480, zmin=None, zmax=None):
    z = np.asarray(z, dtype=float)
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=scale, zmid=zmid, zmin=zmin, zmax=zmax,
                               text=np.round(z, 2), texttemplate="%{text}", xgap=2, ygap=2,
                               hovertemplate="%{y} | %{x}<br>%{z:.3f}<extra></extra>",
                               colorbar=dict(thickness=10, outlinewidth=0)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, h)


def kpi(label, value, sub="", color=NORMAL):
    return (f'<div class="kpi" style="border-top-color:{color}"><div class="kl">{label}</div>'
            f'<div class="kv">{value}</div><div class="ks">{sub}</div></div>')


def note(html):
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


def section(title, rq=None):
    st.markdown(f'<h3 class="sec">{title}</h3>', unsafe_allow_html=True)
    if rq:
        st.markdown(f'<p class="rq">{rq}</p>', unsafe_allow_html=True)


def smp(d, n):
    k = max(1, n // max(1, d["Class"].nunique()))
    return pd.concat([g.sample(min(len(g), k), random_state=1) for _, g in d.groupby("Class")])


def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def _bins(s):
    return s if s.nunique() <= 25 else pd.qcut(s, 20, labels=False, duplicates="drop")


PAIRS = [("DoS", "Normal"), ("Replay", "Normal"), ("DoS", "Replay")]


def _js_core(d):
    out = {f"{a} vs {b}": {} for a, b in PAIRS}
    for f in FEATS:
        ct = pd.crosstab(_bins(d[f]), d["Class"], normalize="columns")
        for a, b in PAIRS:
            out[f"{a} vs {b}"][f] = float(jensenshannon(ct[a].values, ct[b].values, base=2))
    return pd.DataFrame(out)


@st.cache_data(show_spinner="Measuring distribution shifts...")
def js_table(_d):
    return _js_core(_d)


@st.cache_data(show_spinner=False)
def js_balanced(_d):
    n = _d["Class"].value_counts().min()
    return _js_core(pd.concat([g.sample(n, random_state=3) for _, g in _d.groupby("Class")]))


@st.cache_data(show_spinner=False)
def mw_table(_d):
    rows = []
    base = _d.loc[_d.Class == "Normal"]
    for f in CONT:
        for c in ["DoS", "Replay"]:
            a, b = _d.loc[_d.Class == c, f], base[f]
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"Feature": nm(f), "Attack": c, "Cohen d": round(cohen_d(a, b), 3),
                         "Rank-biserial r": round(2 * u / (len(a) * len(b)) - 1, 3),
                         "p-value": f"{p:.1e}", "Median (attack)": round(a.median(), 4),
                         "Median (normal)": round(b.median(), 4)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def boot_ci(_d, f, B=300):
    rng = np.random.default_rng(7)
    res = {}
    for c in ORDER:
        v = _d.loc[_d.Class == c, f].to_numpy()
        m = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
        res[c] = (float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))
    return res


@st.cache_resource(show_spinner="Training random forest...")
def train_rf(_d, drop_session):
    feats = [f for f in FEATS if not (drop_session and f in SESSION_FEATS)]
    X, y = _d[feats], _d["Class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42).fit(Xtr, ytr)
    pred = rf.predict(Xte)
    return dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred, average="macro"),
                cm=confusion_matrix(yte, pred, labels=ORDER),
                imp=pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False))


@st.cache_data(show_spinner="Running PCA...")
def run_pca(_d):
    Z = StandardScaler().fit_transform(_d[FEATS])
    p = PCA(n_components=3, random_state=0).fit(Z)
    c = p.transform(Z)
    out = pd.DataFrame(c, columns=["PC1", "PC2", "PC3"], index=_d.index)
    out["Class"] = _d["Class"].values
    load_ = pd.DataFrame(p.components_.T, index=FEATS, columns=["PC1", "PC2", "PC3"])
    return out, p.explained_variance_ratio_, load_


JT = js_table(df)
TOP = JT[["DoS vs Normal", "Replay vs Normal"]].max(axis=1).sort_values(ascending=False).index.tolist()

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Control panel")
    sel = st.multiselect("Traffic classes", ORDER, default=ORDER)
    lo, hi = int(df["frame.len"].min()), int(df["frame.len"].max())
    fl = st.slider("Frame length (bytes)", lo, hi, (lo, hi))
    layers = st.multiselect("Frame layer", ["Management", "Data"], default=["Management", "Data"])
    samp = st.slider("Points drawn in scatter plots", 2000, 20000, 6000, 1000)
    st.caption("Filters change the charts in every tab. Statistical rankings (shift scores, "
               "random forest, PCA) are always computed on the full dataset so they stay comparable.")
    st.markdown("---")
    st.caption("Dataset: Hassler, Mughal & Ismail (2023), Cyber-Physical Dataset for UAVs Under Normal "
               "Operations and Cyber-Attacks, IEEE DataPort. doi:10.21227/6f22-py65")

fdf = df[df.Class.isin(sel) & df["frame.len"].between(*fl) & df.Layer.isin(layers)]
if fdf.empty:
    st.warning("No packets match the current filters. Widen the filters in the sidebar.")
    st.stop()
present = [c for c in ORDER if c in fdf.Class.unique()]

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
<span class="blip" style="right:210px;top:62px;background:{DOS};box-shadow:0 0 14px {DOS}"></span>
<span class="blip" style="right:120px;top:128px;background:{REPLAY};box-shadow:0 0 14px {REPLAY}"></span>
<span class="blip" style="right:290px;top:150px;background:{NORMAL};box-shadow:0 0 14px {NORMAL}"></span>
<h1>UAV Cyber-Physical Security Analysis</h1>
<div class="sub">The hidden impact of a cyberattack on a drone</div>
<div class="meta">Group The Control Tower: Khansa Aslam, Nayab Gul, Amna Batool. Data Visualizations Lab, Department of
Creative Technologies, Air University. Every chart below responds to the filters in the sidebar.</div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["Mission Overview", "Network Behaviour", "Traffic Anatomy", "Timing & Temporal",
                "Relationships", "Attack Differentiation", "Reliability", "Data Explorer"])

# ============================================================================
# 1. OVERVIEW
# ============================================================================
with tabs[0]:
    section("Mission overview", "Research question: how are observations distributed across normal operation and the attack scenarios?")
    cnt_all = df.Class.value_counts()
    gap_med = df.groupby("Class")["time_since_last_packet"].median()
    deauth = df.assign(d=df.Frame.eq("Deauthentication")).groupby("Class")["d"].mean() * 100
    atk_share = fdf.Class.isin(["DoS", "Replay"]).mean() * 100
    c = st.columns(5)
    c[0].markdown(kpi("Packets in view", f"{len(fdf):,}", f"of {len(df):,} captured"), unsafe_allow_html=True)
    c[1].markdown(kpi("Network features", f"{len(FEATS)}", "Wi-Fi, IP, TCP, UDP layers"), unsafe_allow_html=True)
    c[2].markdown(kpi("Attack share", f"{atk_share:.0f}%", "of packets in view", DOS), unsafe_allow_html=True)
    c[3].markdown(kpi("Class imbalance", f"{cnt_all.max() / cnt_all.min():.2f}x", "largest vs smallest class", REPLAY), unsafe_allow_html=True)
    c[4].markdown(kpi("Attack traffic speed", f"{gap_med['Normal'] / gap_med[['DoS', 'Replay']].mean():.0f}x",
                      "shorter median gap than normal", DOS), unsafe_allow_html=True)
    st.write("")
    top_dos, top_rep = JT["DoS vs Normal"].idxmax(), JT["Replay vs Normal"].idxmax()
    note(f"<b>Finding 1.</b> The feature that shifts most under DoS is <b>{nm(top_dos)}</b> "
         f"(shift score {JT.loc[top_dos, 'DoS vs Normal']:.2f} of 1.00); under Replay it is "
         f"<b>{nm(top_rep)}</b> ({JT.loc[top_rep, 'Replay vs Normal']:.2f}).")
    note(f"<b>Finding 2.</b> Deauthentication frames make up <b>{deauth['DoS']:.0f}%</b> of DoS traffic and "
         f"<b>{deauth['Replay']:.0f}%</b> of Replay traffic, against <b>{deauth['Normal']:.0f}%</b> of normal traffic. "
         "Replay therefore looks much like DoS at the frame level.")
    note(f"<b>Finding 3.</b> The median gap between packets is {gap_med['Normal'] * 1000:.1f} ms in normal flight, "
         f"{gap_med['DoS'] * 1000:.1f} ms under DoS and {gap_med['Replay'] * 1000:.1f} ms under Replay: attacks flood the link.")

    a, b = st.columns([1, 1.25])
    with a:
        cnt = fdf.Class.value_counts().reindex(present)
        fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=0.66, sort=False, textinfo="percent",
                               marker=dict(colors=[CMAP[k] for k in cnt.index], line=dict(color=BG, width=4))))
        fig.add_annotation(text=f"<b>{len(fdf):,}</b><br>packets", showarrow=False, font=dict(size=20))
        show(style(fig, "Class composition", 380))
    with b:
        g = fdf.groupby(["Class", "Layer", "Frame"]).size().reset_index(name="n")
        fig = px.treemap(g, path=[px.Constant("All traffic"), "Class", "Layer", "Frame"], values="n", color="Class",
                         color_discrete_map={**CMAP, "(?)": LINE})
        fig.update_traces(root_color=BG, marker_line_color=BG, textinfo="label+percent parent")
        show(style(fig, "Where the packets sit: class, layer and frame type", 380))

    a, b = st.columns(2)
    with a:
        ct = df.groupby("Class")["frame.len"].agg(["count", "median", "mean"]).reindex(ORDER).round(1)
        fig = go.Figure(go.Bar(x=ct.index, y=ct["count"], marker_color=[CMAP[k] for k in ct.index],
                               text=[f"{v:,}" for v in ct["count"]], textposition="outside"))
        fig.update_yaxes(title="packets", range=[0, ct["count"].max() * 1.15])
        show(style(fig, "Sample size per class (full dataset)", 340))
    with b:
        dup = int(df[FEATS + ["class"]].duplicated().sum())
        st.markdown("##### Data health check")
        table(pd.DataFrame({"Check": ["Missing values", "Duplicate rows", "Constant features", "Rows x columns"],
                            "Result": [str(int(df[FEATS].isna().sum().sum())), str(dup),
                                       str(int((df[FEATS].nunique() <= 1).sum())), f"{df.shape[0]:,} x {len(FEATS) + 1}"]}),
              hide_index=True)
        note("<b>Scope.</b> This dashboard uses the cleaned network capture: normal, DoS (de-authentication) and "
             "Replay classes. Physical telemetry and the Evil Twin and FDI scenarios are not part of this file, so "
             "the cyber-physical comparison is limited to network behaviour.")

# ============================================================================
# 2. NETWORK BEHAVIOUR
# ============================================================================
with tabs[1]:
    section("Network behaviour", "Research question: which network characteristics deviate most from normal operation under each attack?")
    note("<b>Shift score</b> is the Jensen-Shannon distance between a feature's distribution under attack and under "
         "normal flight. 0 means identical, 1 means completely different. It works for every feature, numeric or encoded.")
    n_top = st.slider("Features to show", 5, len(FEATS), 15)
    a, b = st.columns([1.05, 1])
    with a:
        top = TOP[:n_top]
        fig = heat(JT.loc[top, ["DoS vs Normal", "Replay vs Normal"]].values, ["DoS", "Replay"],
                   [nm(f) for f in top], SEQ, "Shift score versus normal traffic", h=max(380, 26 * n_top + 90),
                   zmin=0, zmax=1)
        show(fig)
    with b:
        rows = [{"Feature": nm(f), "Attack": c, "d": cohen_d(df.loc[df.Class == c, f], df.loc[df.Class == "Normal", f])}
                for f in CONT for c in ["DoS", "Replay"]]
        dd = pd.DataFrame(rows)
        fig = px.bar(dd, y="Feature", x="d", color="Attack", barmode="group", orientation="h",
                     color_discrete_map=CMAP, category_orders={"Attack": ["DoS", "Replay"]})
        fig.update_xaxes(title="Cohen's d (negative = lower than normal)")
        fig.update_yaxes(autorange="reversed", title=None)
        show(style(fig, "Direction and size of change in measurable features", max(380, 26 * n_top + 90)))

    st.markdown("##### Feature inspector")
    c1, c2, c3 = st.columns([2, 1.3, 1])
    feat = c1.selectbox("Feature", FEATS, index=FEATS.index("time_since_last_packet"), format_func=nm)
    kind = c2.radio("Chart", ["Violin", "Box", "Histogram", "ECDF"], horizontal=True)
    logv = c3.checkbox("log(1+x) scale", value=feat in ("time_since_last_packet", "wlan.seq", "ip.id"))
    w = fdf[["Class", feat]].copy()
    w["v"] = np.log1p(w[feat]) if logv else w[feat]
    lab = f"log(1+{nm(feat)})" if logv else nm(feat)
    if kind == "Violin":
        fig = px.violin(smp(w, 12000), x="Class", y="v", color="Class", color_discrete_map=CMAP, box=True,
                        category_orders={"Class": present})
        fig.update_yaxes(title=lab)
    elif kind == "Box":
        fig = px.box(w, x="Class", y="v", color="Class", color_discrete_map=CMAP, category_orders={"Class": present})
        fig.update_yaxes(title=lab)
    elif kind == "Histogram":
        fig = px.histogram(w, x="v", color="Class", color_discrete_map=CMAP, barmode="overlay", opacity=0.6,
                           histnorm="percent", nbins=60, category_orders={"Class": present})
        fig.update_xaxes(title=lab)
        fig.update_yaxes(title="% of class")
    else:
        fig = px.ecdf(smp(w, 15000), x="v", color="Class", color_discrete_map=CMAP, category_orders={"Class": present})
        fig.update_xaxes(title=lab)
    show(style(fig, f"{nm(feat)} by class", 430))
    desc = fdf.groupby("Class")[feat].agg(["count", "mean", "median", "std", "min", "max"]).reindex(present).round(4)
    table(desc)

# ============================================================================
# 3. TRAFFIC ANATOMY
# ============================================================================
with tabs[2]:
    section("Traffic anatomy", "How the radio frames and protocol stacks differ between normal flight and each attack.")
    mf = st.slider("Hide flows smaller than (packets)", 10, 1000, 150, 10)
    d = fdf.assign(Proto="Stack " + fdf["frame.protocols"].astype(str))
    A = d.groupby(["Class", "Frame"]).size().reset_index(name="n")
    A = A[A.n >= mf]
    Bt = d.groupby(["Frame", "Proto", "Class"]).size().reset_index(name="n")
    tot = Bt.groupby(["Frame", "Proto"])["n"].sum().reset_index()
    dom = Bt.loc[Bt.groupby(["Frame", "Proto"])["n"].idxmax()][["Frame", "Proto", "Class"]]
    tot = tot.merge(dom, on=["Frame", "Proto"])
    tot = tot[(tot.n >= mf) & tot.Frame.isin(A.Frame)]
    if A.empty or tot.empty:
        st.info("Lower the flow threshold to draw the Sankey diagram.")
    else:
        labels = list(dict.fromkeys(list(A.Class) + list(A.Frame) + list(tot.Proto)))
        ix = {k: i for i, k in enumerate(labels)}
        src = [ix[x] for x in A.Class] + [ix[x] for x in tot.Frame]
        tgt = [ix[x] for x in A.Frame] + [ix[x] for x in tot.Proto]
        val = list(A.n) + list(tot.n)
        col = [rgba(CMAP[x], 0.45) for x in A.Class] + [rgba(CMAP[x], 0.35) for x in tot.Class]
        ncol = [CMAP.get(k, "#3B5568") for k in labels]
        fig = go.Figure(go.Sankey(arrangement="snap",
                                  node=dict(label=labels, color=ncol, pad=14, thickness=16, line=dict(color=BG, width=1)),
                                  link=dict(source=src, target=tgt, value=val, color=col)))
        show(style(fig, "Packet flow: class to frame type to protocol stack (colour = dominant class)", 560))

    a, b = st.columns(2)
    with a:
        mode = st.radio("Bar scale", ["Percent of class", "Packet count"], horizontal=True)
        g = fdf.groupby(["Class", "Frame"]).size().reset_index(name="n")
        if mode == "Percent of class":
            g["n"] = g["n"] / g.groupby("Class")["n"].transform("sum") * 100
        fig = px.bar(g, y="Frame", x="n", color="Class", barmode="group", orientation="h", color_discrete_map=CMAP,
                     category_orders={"Class": present})
        fig.update_xaxes(title="% of class" if mode.startswith("Percent") else "packets")
        fig.update_yaxes(title=None, categoryorder="total ascending")
        show(style(fig, "Frame-type mix", 480))
    with b:
        pv = (fdf.groupby(["Frame", "Class"]).size().unstack(fill_value=0).reindex(columns=present, fill_value=0))
        pv = pv / pv.sum() * 100
        show(heat(pv.values, present, pv.index.tolist(), SEQ, "Share of each class (%) by frame type", h=480, zmin=0))

    cat = st.selectbox("Explore any categorical feature", CATS, index=CATS.index("udp.dstport") if "udp.dstport" in CATS else 0, format_func=nm)
    g = fdf.groupby(["Class", cat]).size().reset_index(name="n")
    g["pct"] = g["n"] / g.groupby("Class")["n"].transform("sum") * 100
    g[cat] = g[cat].astype(str)
    fig = px.bar(g, x=cat, y="pct", color="Class", barmode="group", color_discrete_map=CMAP,
                 category_orders={"Class": present})
    fig.update_yaxes(title="% of class")
    fig.update_xaxes(title=nm(cat), type="category")
    show(style(fig, f"{nm(cat)}: share of packets per class", 380))

# ============================================================================
# 4. TIMING
# ============================================================================
with tabs[3]:
    section("Timing and temporal behaviour", "Research question: what temporal patterns separate attack traffic from normal telemetry?")
    t = fdf[fdf.time_since_last_packet > 0].copy()
    t["lg"] = np.log10(t["time_since_last_packet"])
    a, b = st.columns(2)
    with a:
        fig = px.histogram(t, x="lg", color="Class", barmode="overlay", opacity=0.6, histnorm="percent", nbins=70,
                           color_discrete_map=CMAP, category_orders={"Class": present})
        fig.update_xaxes(title="log10 of inter-packet gap (seconds)")
        fig.update_yaxes(title="% of class")
        show(style(fig, "How long the link waits between packets", 400))
    with b:
        q = np.linspace(0.001, 0.999, 300)
        fig = go.Figure()
        for c in present:
            v = np.quantile(t.loc[t.Class == c, "time_since_last_packet"], q)
            fig.add_trace(go.Scatter(x=v, y=q * 100, mode="lines", name=c, line=dict(color=CMAP[c], width=3)))
        fig.update_xaxes(type="log", title="gap (s, log scale)")
        fig.update_yaxes(title="% of packets with a gap this short or shorter")
        show(style(fig, "Cumulative distribution of gaps", 400))

    c1, c2 = st.columns([1, 3])
    wsz = c1.selectbox("Window (s)", [1, 2, 5, 10], index=1)
    sm = c1.slider("Smoothing (windows)", 1, 15, 3)
    rows = []
    for c in present:
        g = fdf[fdf.Class == c]
        win = (g["t_elapsed"] // wsz).astype(int)
        r = win.value_counts().sort_index() / wsz
        r = r.reindex(range(int(r.index.min()), int(r.index.max()) + 1), fill_value=0)
        rows.append(pd.DataFrame({"t": r.index * wsz, "rate": r.rolling(sm, center=True, min_periods=1).mean().values, "Class": c}))
    rt = pd.concat(rows)
    with c2:
        fig = px.line(rt, x="t", y="rate", color="Class", color_discrete_map=CMAP, category_orders={"Class": present})
        fig.update_traces(line=dict(width=2.5))
        fig.update_xaxes(title="seconds elapsed since the class's first packet")
        fig.update_yaxes(title="packets per second")
        show(style(fig, "Packet rate over time (each class on its own clock)", 400))

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for c in present:
            g = fdf[fdf.Class == c]
            step = max(1, len(g) // 700)
            gs = g.iloc[::step]
            fig.add_trace(go.Scatter(x=gs["t_elapsed"], y=np.arange(0, len(g), step)[:len(gs)], mode="lines", name=c,
                                     line=dict(color=CMAP[c], width=3)))
        fig.update_xaxes(title="elapsed seconds")
        fig.update_yaxes(title="cumulative packets")
        show(style(fig, "Cumulative packets: steeper line means faster traffic", 400))
    with b:
        bur = []
        for c in present:
            v = fdf.loc[fdf.Class == c, "time_since_last_packet"]
            bur += [{"Class": c, "Share": "gap under 1 ms", "pct": (v < 0.001).mean() * 100},
                    {"Class": c, "Share": "gap under 10 ms", "pct": (v < 0.01).mean() * 100},
                    {"Class": c, "Share": "gap over 1 s", "pct": (v > 1).mean() * 100}]
        fig = px.bar(pd.DataFrame(bur), x="Share", y="pct", color="Class", barmode="group", color_discrete_map=CMAP,
                     category_orders={"Class": present})
        fig.update_yaxes(title="% of packets")
        fig.update_xaxes(title=None)
        show(style(fig, "Burstiness profile", 400))

    dh = smp(t, samp)
    fig = px.density_heatmap(dh, x="lg", y="frame.len", facet_col="Class", nbinsx=45, nbinsy=35,
                             color_continuous_scale=SEQ, category_orders={"Class": present})
    fig.update_xaxes(title="log10 gap (s)")
    fig.update_yaxes(title=None)
    fig.for_each_annotation(lambda x: x.update(text=x.text.split("=")[-1]))
    show(style(fig, "Gap versus frame length: where each class lives", 400))

# ============================================================================
# 5. RELATIONSHIPS
# ============================================================================
with tabs[4]:
    section("Feature relationships", "Which features move together, and does that structure change under attack?")
    c1, c2, c3 = st.columns([2.2, 1.3, 1.2])
    fs = c1.multiselect("Features", FEATS, default=CONT, format_func=nm)
    scope = c2.selectbox("Scope", ["All", "Normal", "DoS", "Replay", "DoS minus Normal", "Replay minus Normal"])
    meth = c3.radio("Method", ["spearman", "pearson"], horizontal=True)
    if len(fs) >= 2:
        def cm_(cls):
            d_ = df if cls == "All" else df[df.Class == cls]
            return d_[fs].corr(method=meth).fillna(0)
        if "minus" in scope:
            z = cm_(scope.split(" minus ")[0]) - cm_("Normal")
            ttl = f"Change in correlation: {scope}"
        else:
            z, ttl = cm_(scope), f"{meth.title()} correlation: {scope}"
        show(heat(z.values, [nm(f) for f in fs], [nm(f) for f in fs], DIV, ttl, zmid=0, h=520))
    else:
        st.info("Pick at least two features.")

    st.markdown("##### Scatter explorer")
    c1, c2, c3, c4 = st.columns([1.5, 1.5, 1, 1])
    xf = c1.selectbox("X axis", FEATS, index=FEATS.index("frame.len"), format_func=nm)
    yf = c2.selectbox("Y axis", FEATS, index=FEATS.index("time_since_last_packet"), format_func=nm)
    lx, ly = c3.checkbox("log X"), c4.checkbox("log Y")
    sc = smp(fdf, samp).copy()
    sc["x"] = sc[xf] + np.random.default_rng(1).normal(0, 0.01 * (sc[xf].std() + 1e-9), len(sc))
    sc["y"] = sc[yf] + np.random.default_rng(2).normal(0, 0.01 * (sc[yf].std() + 1e-9), len(sc))
    if lx:
        sc["x"] = np.log1p(sc[xf])
    if ly:
        sc["y"] = np.log1p(sc[yf])
    fig = px.scatter(sc, x="x", y="y", color="Class", color_discrete_map=CMAP, opacity=0.55, render_mode="webgl",
                     marginal_x="histogram", marginal_y="histogram", category_orders={"Class": present})
    fig.update_traces(marker=dict(size=5), selector=lambda t: t.type.startswith("scatter"))
    fig.update_xaxes(title=("log(1+" + nm(xf) + ")") if lx else nm(xf), row=1, col=1)
    fig.update_yaxes(title=("log(1+" + nm(yf) + ")") if ly else nm(yf), row=1, col=1)
    show(style(fig, f"{nm(yf)} versus {nm(xf)} (light jitter added to show overlapping points)", 560))

    a, b = st.columns(2)
    with a:
        pc, ev, lo_ = run_pca(df)
        dim = st.radio("PCA view", ["2D", "3D"], horizontal=True)
        ps = pc.loc[smp(fdf, samp).index]
        if dim == "2D":
            fig = px.scatter(ps, x="PC1", y="PC2", color="Class", color_discrete_map=CMAP, opacity=0.5,
                             render_mode="webgl", category_orders={"Class": present})
            fig.update_xaxes(title=f"PC1 ({ev[0] * 100:.1f}% variance)")
            fig.update_yaxes(title=f"PC2 ({ev[1] * 100:.1f}% variance)")
        else:
            fig = px.scatter_3d(ps, x="PC1", y="PC2", z="PC3", color="Class", color_discrete_map=CMAP, opacity=0.6,
                                category_orders={"Class": present})
            fig.update_traces(marker=dict(size=2.5))
        show(style(fig, "PCA projection of all 32 features", 470))
    with b:
        top8 = TOP[:8]
        rk = df[top8].rank(pct=True)
        prof = rk.groupby(df["Class"]).mean().reindex(present)
        fig = go.Figure()
        for c in present:
            r = prof.loc[c].values
            fig.add_trace(go.Scatterpolar(r=list(r) + [r[0]], theta=[nm(f) for f in top8] + [nm(top8[0])], name=c,
                                          fill="toself", opacity=0.55, line=dict(color=CMAP[c], width=2.5),
                                          fillcolor=rgba(CMAP[c], 0.18)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], gridcolor=LINE, tickfont=dict(size=10)),
                                     angularaxis=dict(gridcolor=LINE)))
        show(style(fig, "Behavioural fingerprint (average percentile of the 8 most shifted features)", 470))

    sub = smp(fdf, 2500)
    codes = {"Normal": 0, "DoS": 1, "Replay": 2}
    fig = go.Figure(go.Parcoords(
        line=dict(color=sub["Class"].map(codes), cmin=0, cmax=2,
                  colorscale=[[0, NORMAL], [0.333, NORMAL], [0.333, DOS], [0.667, DOS], [0.667, REPLAY], [1, REPLAY]]),
        dimensions=[dict(label=nm(f)[:20], values=sub[f].rank(pct=True)) for f in TOP[:8]],
        labelfont=dict(color=TEXT, size=12), tickfont=dict(color=MUTED), rangefont=dict(color=MUTED)))
    show(style(fig, "Parallel coordinates: drag along an axis to brush a range (blue Normal, red DoS, amber Replay)", 430))

# ============================================================================
# 6. DIFFERENTIATION
# ============================================================================
with tabs[5]:
    section("Attack differentiation", "Research question: which features separate the scenarios best, and which attacks look alike?")
    a, b = st.columns(2)
    with a:
        M = np.zeros((3, 3))
        for i, x in enumerate(ORDER):
            for j, y in enumerate(ORDER):
                if i != j:
                    key = f"{x} vs {y}" if f"{x} vs {y}" in JT else f"{y} vs {x}"
                    M[i, j] = JT[key].mean()
        show(heat(M, ORDER, ORDER, SEQ, "Average feature shift between classes (low = similar)", h=380, zmin=0))
        pairs = {"DoS and Replay": M[1, 2], "Normal and DoS": M[0, 1], "Normal and Replay": M[0, 2]}
        near = min(pairs, key=pairs.get)
        note(f"<b>Most similar pair:</b> {near} (average shift {pairs[near]:.2f}). The larger the number, the easier the pair is to tell apart.")
    with b:
        k = st.slider("Features to rank", 5, 20, 12, key="rank_k")
        s_ = JT["DoS vs Replay"].sort_values(ascending=False).head(k)
        fig = go.Figure(go.Bar(y=[nm(f) for f in s_.index], x=s_.values, orientation="h", marker_color=REPLAY,
                               text=np.round(s_.values, 2), textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="shift score", range=[0, max(0.1, s_.max() * 1.18)])
        show(style(fig, "What tells DoS apart from Replay", 380))

    st.markdown("##### How well can the three classes be told apart?")
    drop = st.toggle("Exclude capture-session identifiers (sequence numbers, IP id, ports, payload bytes)", value=True,
                     help="These can reveal when a packet was recorded rather than how it behaves. Excluding them gives a fairer test.")
    R = train_rf(df, drop)
    c = st.columns(3)
    c[0].markdown(kpi("Accuracy (25% held-out)", f"{R['acc'] * 100:.2f}%", "random forest, 150 trees"), unsafe_allow_html=True)
    c[1].markdown(kpi("Macro F1", f"{R['f1']:.3f}", "balances all three classes", REPLAY), unsafe_allow_html=True)
    c[2].markdown(kpi("Features used", f"{len(R['imp'])}", "after exclusions", DOS), unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        cmn = R["cm"] / R["cm"].sum(axis=1, keepdims=True) * 100
        fig = heat(cmn, [f"pred {x}" for x in ORDER], [f"true {x}" for x in ORDER], SEQ, "Confusion matrix (% of each true class)", h=400, zmin=0, zmax=100)
        show(fig)
    with b:
        imp = R["imp"].head(12)
        fig = go.Figure(go.Bar(y=[nm(f) for f in imp.index], x=imp.values, orientation="h", marker_color=NORMAL))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="importance")
        show(style(fig, "Features the model relies on most", 400))
    t1, t2 = R["imp"].index[:2]
    c1, c2 = st.columns(2)
    f1_ = c1.selectbox("Feature A", FEATS, index=FEATS.index(t1), format_func=nm, key="pa")
    f2_ = c2.selectbox("Feature B", FEATS, index=FEATS.index(t2), format_func=nm, key="pb")
    sc = smp(fdf, samp).copy()
    sc["a"] = sc[f1_] + np.random.default_rng(3).normal(0, 0.012 * (sc[f1_].std() + 1e-9), len(sc))
    sc["b"] = sc[f2_] + np.random.default_rng(4).normal(0, 0.012 * (sc[f2_].std() + 1e-9), len(sc))
    fig = px.scatter(sc, x="a", y="b", color="Class", color_discrete_map=CMAP, opacity=0.55, render_mode="webgl",
                     category_orders={"Class": present})
    fig.update_traces(marker=dict(size=5))
    fig.update_xaxes(title=nm(f1_))
    fig.update_yaxes(title=nm(f2_))
    show(style(fig, "A feature pair and how well it separates the classes", 460))

# ============================================================================
# 7. RELIABILITY
# ============================================================================
with tabs[6]:
    section("Consistency and reliability", "Research question: are the differences stable, or driven by outliers, drift and sample size?")
    rf_ = st.selectbox("Feature to examine", CONT, index=CONT.index("time_since_last_packet"), format_func=nm, key="rel")
    a, b = st.columns(2)
    with a:
        fig = px.box(fdf, x="Class", y=rf_, color="Class", color_discrete_map=CMAP, points="outliers",
                     category_orders={"Class": present})
        fig.update_yaxes(title=nm(rf_), type="log" if (fdf[rf_] > 0).all() else "linear")
        show(style(fig, f"Spread and outliers: {nm(rf_)}", 400))
    with b:
        ob = {}
        for c_ in present:
            g = df[df.Class == c_]
            row = {}
            for f in CONT:
                q1, q3 = g[f].quantile([0.25, 0.75])
                i_ = q3 - q1
                row[nm(f)] = 100 * ((g[f] < q1 - 1.5 * i_) | (g[f] > q3 + 1.5 * i_)).mean() if i_ > 0 else np.nan
            ob[c_] = row
        O = pd.DataFrame(ob)
        show(heat(O.values, list(O.columns), list(O.index), SEQ, "Tukey outliers (% of class); blank = no spread", h=400, zmin=0))

    a, b = st.columns(2)
    with a:
        K = st.slider("Chronological segments", 3, 12, 6)
        rows = []
        for c_ in present:
            for i, ch in enumerate(np.array_split(df.loc[df.Class == c_, rf_].to_numpy(), K)):
                rows.append({"Class": c_, "Segment": i + 1, "Median": float(np.median(ch))})
        fig = px.line(pd.DataFrame(rows), x="Segment", y="Median", color="Class", markers=True, color_discrete_map=CMAP,
                      category_orders={"Class": present})
        fig.update_traces(line=dict(width=3), marker=dict(size=9))
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(title=f"median {nm(rf_)}")
        show(style(fig, "Does the difference hold across the capture? (flat lines mean stable)", 400))
    with b:
        ci = boot_ci(df, rf_)
        fig = go.Figure()
        for c_ in ORDER:
            m, l_, u_ = ci[c_]
            fig.add_trace(go.Scatter(x=[c_], y=[m], mode="markers", name=c_, marker=dict(color=CMAP[c_], size=14),
                                     error_y=dict(type="data", symmetric=False, array=[u_ - m], arrayminus=[m - l_],
                                                  color=CMAP[c_], thickness=3, width=10)))
        fig.update_yaxes(title=f"median {nm(rf_)}")
        show(style(fig, "Median with 95% bootstrap interval (300 resamples)", 400))

    a, b = st.columns(2)
    with a:
        JB = js_balanced(df)
        cmp_ = pd.DataFrame({"Full": JT["DoS vs Normal"], "Balanced": JB["DoS vs Normal"], "Feature": [nm(f) for f in JT.index]})
        cmp2 = pd.DataFrame({"Full": JT["Replay vs Normal"], "Balanced": JB["Replay vs Normal"], "Feature": [nm(f) for f in JT.index]})
        cmp_["Attack"], cmp2["Attack"] = "DoS", "Replay"
        cc = pd.concat([cmp_, cmp2])
        fig = px.scatter(cc, x="Full", y="Balanced", color="Attack", color_discrete_map=CMAP, hover_name="Feature", opacity=0.8)
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=MUTED, dash="dot"))
        fig.update_traces(marker=dict(size=9))
        fig.update_xaxes(title="shift score, full data", range=[0, 1])
        fig.update_yaxes(title="shift score, classes downsampled to equal size", range=[0, 1])
        show(style(fig, "Is the result an artefact of unequal class sizes?", 420))
        rho = stats.spearmanr(cc["Full"], cc["Balanced"])[0]
        note(f"Points hugging the dotted line mean unequal sample sizes do not drive the result. Rank agreement between the two runs: <b>{rho:.3f}</b>.")
    with b:
        st.markdown("##### Significance and effect size versus normal")
        table(mw_table(df), hide_index=True, height=430)

# ============================================================================
# 8. DATA EXPLORER
# ============================================================================
with tabs[7]:
    section("Data explorer", "Inspect, filter and export the packets behind every chart.")
    cols = st.multiselect("Columns", ["Class", "Layer", "Frame"] + FEATS,
                          default=["Class", "Layer", "Frame", "frame.len", "wlan.duration", "ip.len", "time_since_last_packet"])
    if cols:
        view = fdf[cols]
        table(view, height=420)
        st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode(), "uav_filtered.csv", "text/csv")
    st.markdown("##### Summary statistics of the filtered packets")
    table(fdf[FEATS].describe().T.round(4))

st.caption("References: [1] S. Hassler, U. Mughal, M. Ismail, IEEE DataPort, 2023, doi:10.21227/6f22-py65. "
           "[2] Hassler et al., IEEE Trans. Intell. Transp. Syst., 25(6), 2024, doi:10.1109/TITS.2023.3339728.")

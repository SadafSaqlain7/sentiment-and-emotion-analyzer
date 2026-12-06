import json, re, time, unicodedata
from pathlib import Path
import altair as alt
import numpy as np, pandas as pd, streamlit as st, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).parent
CFG = json.load(open(HERE / "model" / "config.json"))
CLASSES = CFG["classes"]
PALETTE = {"neutral": "#94a3b8", "anger": "#ef4444", "happy": "#facc15", "sad": "#3b82f6", "fear": "#a855f7",
           "surprise": "#f97316", "disgust": "#84cc16", "contempt": "#b45309", "sarcastic": "#ec4899",
           "excited": "#fb923c", "sympathetic": "#38bdf8", "hopeful": "#2dd4bf", "no text": "#475569"}
DOMAIN = [c for c in PALETTE if c in CLASSES or c == "no text"]
COLOR_SCALE = alt.Scale(domain=DOMAIN, range=[PALETTE[c] for c in DOMAIN])

CSS = """
<style>
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, #0f766e 0%, #1d4ed8 60%, #7c3aed 100%);}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;}
.hero p {margin: .4rem 0 0 0; color: #e0f2fe; font-size: 1.02rem;}
.card {background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 1rem 1.2rem; height: 100%;}
.card .k {color: #94a3b8; font-size: .82rem; text-transform: uppercase; letter-spacing: .05em;}
.card .v {color: #f8fafc; font-size: 1.7rem; font-weight: 700; margin-top: .15rem;}
.card .s {color: #64748b; font-size: .8rem;}
.step {background:#1e293b; border-left: 4px solid #2dd4bf; border-radius: 8px; padding: .7rem 1rem; margin-bottom: .6rem;}
</style>
"""


def clean_urdu(s):
    # same cleaning that was applied before the model was trained
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("ي", "ی").replace("ك", "ک").replace("ـ", "")
    s = re.sub("[ً-ٰٟ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\b(\w+(?:\s+\w+){0,3}?)(?:\s+\1\b){3,}", r"\1", s)
    return s


def validate(df):
    # returns (clean dataframe or None, error message or None, list of warnings)
    notes = []
    df = df.copy()
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df["transcript"] = df["human_transcript"]
        notes.append("Column 'transcript' not found - using 'human_transcript' instead.")
    missing = [c for c in ("start_s", "transcript") if c not in df.columns]
    if missing:
        return None, "Missing required column(s): " + ", ".join(missing) + ". The CSV needs at least 'start_s' and 'transcript'.", notes
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    bad = int(df["start_s"].isna().sum())
    if bad == len(df):
        return None, "Column 'start_s' contains no valid numbers (seconds from the start of the episode).", notes
    if bad:
        notes.append(f"{bad} row(s) with a non-numeric start_s were dropped.")
        df = df.dropna(subset=["start_s"])
    df["transcript"] = df["transcript"].fillna("").astype(str)
    df = df.sort_values("start_s", kind="stable")
    return df.reset_index(drop=True), None, notes


def build_head():
    d, c = CFG["dim"], len(CLASSES)
    if CFG["kind"] == "lr":
        return nn.Linear(d, c)
    return nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, c))


@st.cache_resource(show_spinner="Loading the language model (first run only, about a minute)...")
def load_model():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(CFG["encoder"])
    enc = AutoModel.from_pretrained(CFG["encoder"]).eval()
    head = build_head()
    head.load_state_dict(torch.load(HERE / "model" / "head.pt", map_location="cpu"))
    head.eval()
    return tok, enc, head, np.load(HERE / "model" / "mu.npy"), np.load(HERE / "model" / "sd.npy")


@torch.inference_mode()
def predict_probs(texts, tok, enc, head, mu, sd, progress=None, bs=16):
    n = len(texts)
    feats = np.zeros((n, CFG["dim"]), np.float32)
    order = np.argsort([len(t) for t in texts])
    for i in range(0, n, bs):
        idx = order[i:i + bs]
        e = tok([CFG["prefix"] + texts[j] for j in idx], padding=True, truncation=True,
                max_length=CFG["max_len"], return_tensors="pt")
        h = enc(**e).last_hidden_state
        if CFG["pooling"] == "mean":
            m = e["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)
        else:
            v = h[:, 0]
        feats[idx] = v.float().numpy()
        if progress is not None:
            progress(min(i + bs, n) / max(n, 1))
    x = torch.tensor((feats - mu) / sd, dtype=torch.float32)
    lp = F.log_softmax(head(x), 1).numpy()
    a = float(CFG.get("smooth_a", 0.0))
    if a > 0 and len(lp) > 1:                      # blend each clip with its previous/next clip (clips are in time order)
        prev = np.vstack([lp[:1], lp[:-1]]); nxt = np.vstack([lp[1:], lp[-1:]])
        lp = lp + a * (prev + nxt) / 2
    lp = lp + np.array(CFG.get("bias", [0.0] * lp.shape[1]), dtype=np.float32)
    lp = lp - lp.max(1, keepdims=True); pr = np.exp(lp)
    return pr / pr.sum(1, keepdims=True)


def run_pipeline(df, model_bundle, progress=None):
    tok, enc, head, mu, sd = model_bundle
    texts = [clean_urdu(t) for t in df["transcript"]]
    has_text = np.array([len(t) > 0 for t in texts])
    out = df[["start_s"]].copy()
    out.insert(0, "clip", np.arange(1, len(df) + 1))
    out["minute"] = (out["start_s"] / 60).round(2)
    out["transcript"] = df["transcript"].values
    out["emotion"] = "no text"
    out["confidence"] = np.nan
    out["second_choice"] = ""
    if has_text.any():
        probs = predict_probs([t for t, k in zip(texts, has_text) if k], tok, enc, head, mu, sd, progress)
        top = probs.argsort(1)[:, ::-1]
        pos = np.where(has_text)[0]
        out.loc[pos, "emotion"] = [CLASSES[i] for i in top[:, 0]]
        out.loc[pos, "confidence"] = probs[np.arange(len(probs)), top[:, 0]].round(3)
        out.loc[pos, "second_choice"] = [CLASSES[i] for i in top[:, 1]]
    return out


# ------------------------------------------------------------------ analysis helpers
def bin_shares(pred, bin_min=5):
    d = pred[pred["emotion"] != "no text"].copy()
    d["bin"] = (d["start_s"] // (bin_min * 60)).astype(int)
    sh = d.groupby(["bin", "emotion"]).size().unstack(fill_value=0)
    sh = sh.div(sh.sum(1), axis=0)
    sh.index = [f"{b * bin_min}-{(b + 1) * bin_min}" for b in sh.index]
    return sh


def trend_long(pred, bin_min):
    sh = bin_shares(pred, bin_min).reset_index().rename(columns={"index": "window"})
    return sh.melt(id_vars="window", var_name="emotion", value_name="share")


def trend_chart(pred, bin_min, show_neutral):
    d = trend_long(pred, bin_min)
    if not show_neutral:
        d = d[d["emotion"] != "neutral"]
    order = list(dict.fromkeys(d["window"]))
    return (alt.Chart(d).mark_bar().encode(
        x=alt.X("window:N", sort=order, title=f"minutes from start ({bin_min}-minute bins)"),
        y=alt.Y("share:Q", stack="zero", title="share of clips", axis=alt.Axis(format="%")),
        color=alt.Color("emotion:N", scale=COLOR_SCALE, legend=alt.Legend(orient="bottom")),
        tooltip=["window", "emotion", alt.Tooltip("share:Q", format=".1%")]).properties(height=360))


def nonneutral_chart(pred, bin_min):
    sh = bin_shares(pred, bin_min)
    d = pd.DataFrame({"window": sh.index, "non_neutral": 1 - sh.get("neutral", 0)})
    order = list(d["window"])
    return (alt.Chart(d).mark_area(line={"color": "#2dd4bf"}, color="#2dd4bf33", point=True).encode(
        x=alt.X("window:N", sort=order, title="minutes from start"),
        y=alt.Y("non_neutral:Q", title="non-neutral share", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["window", alt.Tooltip("non_neutral:Q", format=".1%")]).properties(height=220))


def distribution_chart(pred):
    d = pred[pred["emotion"] != "no text"]["emotion"].value_counts().rename_axis("emotion").reset_index(name="clips")
    d["share"] = d["clips"] / d["clips"].sum()
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("emotion:N", sort="-x", title=None),
        x=alt.X("clips:Q", title="clips"),
        color=alt.Color("emotion:N", scale=COLOR_SCALE, legend=None),
        tooltip=["emotion", "clips", alt.Tooltip("share:Q", format=".1%")]).properties(height=320))


def timeline_chart(pred):
    d = pred[pred["emotion"] != "no text"].copy()
    d["snippet"] = d["transcript"].str.slice(0, 90)
    order = [c for c in CLASSES if c in set(d["emotion"])]
    return (alt.Chart(d).mark_circle(size=70, opacity=0.85).encode(
        x=alt.X("minute:Q", title="minutes from start"),
        y=alt.Y("emotion:N", sort=order, title=None),
        color=alt.Color("emotion:N", scale=COLOR_SCALE, legend=None),
        tooltip=["clip", "minute", "emotion", "confidence", "second_choice", "snippet"]).properties(height=340).interactive())


def card(col, key, value, sub=""):
    col.markdown(f'<div class="card"><div class="k">{key}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def template_csv():
    return pd.DataFrame({"start_s": [0, 14.5, 29.0], "transcript": ["پہلا جملہ یہاں لکھیں", "دوسرا جملہ", "تیسرا جملہ"]}) \
        .to_csv(index=False).encode("utf-8-sig")


# ------------------------------------------------------------------ pages
def render_results(pred, secs, bin_min, min_conf, show_neutral):
    ok = pred[pred["emotion"] != "no text"]
    nn_share = float((ok["emotion"] != "neutral").mean()) if len(ok) else 0.0
    nn_counts = ok[ok["emotion"] != "neutral"]["emotion"].value_counts()
    top_nn = nn_counts.index[0] if len(nn_counts) else "none"
    sh = bin_shares(pred, bin_min)
    peak = (1 - sh["neutral"]).idxmax() if len(sh) and "neutral" in sh else "-"

    c = st.columns(5)
    card(c[0], "Clips", f"{len(pred):,}", f"{len(pred) - len(ok)} without text")
    card(c[1], "Length", f"{pred['start_s'].max() / 60:.0f} min")
    card(c[2], "Non-neutral", f"{nn_share:.0%}", "of clips with text")
    card(c[3], "Top emotion (non-neutral)", top_nn, f"{int(nn_counts.iloc[0]) if len(nn_counts) else 0} clips")
    card(c[4], "Processing time", f"{secs:.0f} s", "on this server")
    st.write("")
    st.info(f"Most emotional window: minutes **{peak}**. Most frequent non-neutral emotion: **{top_nn}**.")

    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Emotion trends", "Per-clip timeline", "Predictions table", "About the model"])
    with t1:
        st.subheader("How the episode sounds overall")
        st.altair_chart(distribution_chart(pred), width="stretch")
        st.caption("Neutral dominates in every podcast, so look at the non-neutral bars.")
    with t2:
        st.subheader(f"Emotion share per {bin_min}-minute bin")
        st.altair_chart(trend_chart(pred, bin_min, show_neutral), width="stretch")
        st.altair_chart(nonneutral_chart(pred, bin_min), width="stretch")
        with st.expander("Show the numbers"):
            st.dataframe(sh.round(3), width="stretch")
    with t3:
        st.subheader("Predicted emotion of every clip")
        st.altair_chart(timeline_chart(pred), width="stretch")
        st.caption("Hover a dot to read the clip text, confidence and second choice. Scroll or drag to zoom.")
    with t4:
        f1, f2, f3 = st.columns([2, 1, 2])
        pick = f1.multiselect("Emotions", [c for c in CLASSES], default=[], placeholder="All emotions")
        conf = f2.slider("Min. confidence", 0.0, 1.0, float(min_conf), 0.05)
        q = f3.text_input("Search transcript")
        view = pred.copy()
        if pick:
            view = view[view["emotion"].isin(pick)]
        view = view[(view["confidence"].fillna(1) >= conf)]
        if q:
            view = view[view["transcript"].str.contains(q, case=False, regex=False)]
        st.caption(f"{len(view):,} of {len(pred):,} clips shown")
        st.dataframe(view, width="stretch", height=420, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download full predictions (CSV)", pred.to_csv(index=False).encode("utf-8-sig"),
                           file_name="predicted_emotions.csv", mime="text/csv", width="stretch")
        d2.download_button("Download filtered view (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                           file_name="predicted_emotions_filtered.csv", mime="text/csv", width="stretch")
    with t5:
        st.subheader("Model")
        st.write(f"**Encoder:** `{CFG['encoder']}` ({CFG['pooling']} pooling), frozen. "
                 f"**Classifier:** {CFG['kind'].upper()} head over {len(CLASSES)} human-annotated emotions. "
                 f"**Training:** square-root class weights, per-class bias and neighbour smoothing tuned on validation episodes.")
        st.write(f"**Held-out episodes (one split):** macro-F1 {CFG['heldout_macro_f1']}, UAR {CFG['heldout_uar']}.")
        st.warning("Limits: the model reads text only, so it cannot hear tone. Sarcasm and mild emotions are often predicted "
                   "as neutral, and human labellers themselves agree only moderately. Treat results as trends, not verdicts on single clips.")


def landing():
    a, b = st.columns([3, 2])
    with a:
        st.markdown("#### How it works")
        st.markdown('<div class="step"><b>1.</b> Prepare a CSV with two columns: <code>start_s</code> (seconds from the start) '
                    'and <code>transcript</code> (the clip text).</div>'
                    '<div class="step"><b>2.</b> Upload it with the box above. A progress bar shows the analysis.</div>'
                    '<div class="step"><b>3.</b> Explore emotion trends, the per-clip timeline and the predictions table, then download the CSV.</div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown("#### Not sure about the format?")
        st.download_button("Download a template CSV", template_csv(), file_name="template.csv", mime="text/csv")
        st.caption("Extra columns are fine and are ignored.")


def main():
    st.set_page_config(page_title="Urdu Podcast Emotion Explorer", page_icon="🎙️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🎙️ Urdu Podcast Emotion Explorer</h1>'
                '<p>Upload a transcribed episode and see how emotions change over time. Nothing is stored; files are processed in memory.</p></div>',
                unsafe_allow_html=True)
    with st.sidebar:
        st.header("Settings")
        bin_min = st.select_slider("Time bin (minutes)", options=[1, 2, 3, 5, 10], value=5)
        show_neutral = st.toggle("Show neutral in trend chart", value=False)
        min_conf = st.slider("Default min. confidence for table", 0.0, 1.0, 0.0, 0.05)
        st.divider()
        st.caption(f"Model: {CFG['encoder']}")
        st.caption("Text-only: it cannot hear tone.")
    up = st.file_uploader("Episode CSV (needs start_s and transcript)", type=["csv"])
    if up is None:
        landing()
        st.stop()
    try:
        raw = pd.read_csv(up, encoding="utf-8-sig")
    except Exception as ex:
        st.error(f"Could not read the file as a CSV: {ex}")
        st.stop()
    df, err, notes = validate(raw)
    for n in notes:
        st.warning(n)
    if err:
        st.error(err)
        st.stop()
    key = (up.name, up.size)
    if st.session_state.get("key") != key:
        bundle = load_model()
        bar = st.progress(0.0, text="Predicting emotions...")
        t0 = time.time()
        pred = run_pipeline(df, bundle, progress=lambda f: bar.progress(f, text=f"Predicting emotions... {int(f * 100)}%"))
        bar.empty()
        st.session_state["key"], st.session_state["pred"], st.session_state["secs"] = key, pred, time.time() - t0
    render_results(st.session_state["pred"], st.session_state["secs"], bin_min, min_conf, show_neutral)


if __name__ == "__main__":
    main()

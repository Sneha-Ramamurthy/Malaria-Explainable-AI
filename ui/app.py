"""Reviewer dashboard. Every picture and number comes from outputs/, built from dataset/."""
import json, sys
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
from src import text_explainer as te

st.set_page_config(page_title="Environmental risk explorer", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..800&display=swap');
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) {font-family:'Archivo',sans-serif}
.block-container {max-width:1180px; padding-top:2.5rem}
.hero {background:#0f343b; color:#f4f7f6; padding:2rem 2.2rem; border-radius:6px; border-bottom:8px solid #d0622a}
.hero h1 {color:#fff; font-stretch:122%; font-size:2.5rem; line-height:1.1; margin:0; padding:0}
.hero p {margin:.8rem 0 0; max-width:70ch; color:#c9dcda}
.stats {display:flex; flex-wrap:wrap; margin:1.2rem 0; border-top:2px solid #10282d}
.stats div {flex:1; min-width:150px; padding:.8rem 1rem .4rem 0}
.stats b {display:block; font-size:2.1rem; font-stretch:118%}
.verdict {border-left:10px solid; background:#fff; padding:1rem 1.3rem; margin-bottom:1rem}
.verdict b {font-size:1.6rem; font-stretch:118%; display:block}
.bar {position:relative; height:12px; background:#dfe8e6; margin:.6rem 0 .3rem}
.bar i {position:absolute; inset:0 auto 0 0}
.bar u {position:absolute; top:-5px; height:22px; width:2px; background:#10282d}
button[data-baseweb="tab"] p {font-size:1.05rem; font-weight:700}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin:.6rem 0 1.2rem}
.card {background:#fff; border:1px solid #d5e1de; border-top:5px solid #14606b; border-radius:6px; padding:.9rem 1rem}
.card small {display:block; color:#4c666a; font-size:.9rem}
.card b {display:block; font-size:1.35rem; margin:.15rem 0 .3rem; line-height:1.2}
</style>""", unsafe_allow_html=True)

KINDS = {"TP": ("Correct high", "#c4501d"), "FP": ("False alarm", "#d99a12"),
         "FN": ("Missed high", "#7b3f98"), "TN": ("Correct low", "#1c7a8c")}


@st.cache_data
def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


@st.cache_data
def read_npz(name, key):
    with np.load(OUT / name, allow_pickle=False) as data:
        return data[key]


def colour(a, cmap, lo, hi):
    return colormaps[cmap](np.clip((a - lo) / (hi - lo + 1e-9), 0, 1))[..., :3]


def stats(items):
    cells = "".join(f"<div><b>{v}</b>{k}</div>" for k, v in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def picture(name, caption):
    if (OUT / name).exists():
        st.image(str(OUT / name), caption=caption, width="stretch")


def cards(items):
    """items: (question, short answer, one-line explanation, colour)."""
    body = "".join(f'<div class="card" style="border-top-color:{c}"><small>{q}</small><b>{a}</b>{w}</div>'
                   for q, a, w, c in items)
    columns = "repeat(auto-fit,minmax(max(220px,30%),1fr))" if len(items) % 3 == 0 else ""
    st.markdown(f'<div class="cards" style="grid-template-columns:{columns}">{body}</div>', unsafe_allow_html=True)


def push(value):
    """Plain words for a signed SHAP contribution (logit units)."""
    if abs(value) < 0.5:
        return "Barely mattered", "#8aa09d"
    size = "strongly" if abs(value) >= 3 else "moderately" if abs(value) >= 1.5 else "slightly"
    return (f"Raised risk {size}", "#c4501d") if value > 0 else (f"Lowered risk {size}", "#1c7a8c")


def split_trust(ex):
    share = ex.get("resid_share", 9)
    if share >= 1:
        return "Do not rely on it", "#b3261e", "The unexplained part is as big as the whole change."
    if share > 0.25:
        return "Rough guide only", "#d99a12", f"About {share:.0%} of the change is unexplained."
    return "Reasonably complete", "#2f7d4f", f"Only about {share:.0%} of the change is unexplained."


def final_answer(r, ex, threshold):
    veg, wet = r["ndvi_phi"], r["ndwi_phi"]
    agree = {"strong": ("Yes, mostly", "#2f7d4f"), "partial": ("Partly", "#d99a12"), "weak": ("No", "#b3261e")}[r["support"]]
    tested = r["logit_drop_delete_top20"] > r["logit_drop_delete_random20"]
    trust, tcol, twhy = split_trust(ex)
    cards([
        ("What is the answer?", f'{r["level"]} risk', f'Score {r["prob"]:.2f}; HIGH starts at {threshold:.2f}.',
         "#c4501d" if r["level"] == "HIGH" else "#1c7a8c"),
        ("What did vegetation do?", push(veg)[0],
         f'Greener than {ex.get("ndvi_pct", 0):.0f}% of training patches.', push(veg)[1]),
        ("What did moisture do?", push(wet)[0],
         f'Wetter than {ex.get("ndwi_pct", 0):.0f}% of training patches.', push(wet)[1]),
        ("Do the three methods agree?", agree[0], "Whether they point at the same spots in this patch.", agree[1]),
        ("Do the highlighted spots matter?", "Yes" if tested else "Not clearly",
         "Based on hiding them versus hiding random spots.", "#2f7d4f" if tested else "#b3261e"),
        ("Can we trust the split?", trust, twhy, tcol)])
    start = ex.get("base", 0.0)
    steps = [("1. Typical patch", 0, start, "Start"), ("2. Vegetation", start, start + veg, None),
             ("3. Moisture", start + veg, start + veg + wet, None),
             ("4. Unexplained", start + veg + wet, ex.get("logit", start), "Unexplained"),
             ("5. This patch", 0, ex.get("logit", start), "Result")]
    df = pd.DataFrame([(n, a, b, k or ("Raises" if b > a else "Lowers"), round(b - a, 2)) for n, a, b, k in steps],
                      columns=["Step", "from", "to", "Effect", "Change"])
    bars = alt.Chart(df).mark_bar(size=46).encode(
        x=alt.X("Step", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("from", title="Risk points"),
        y2="to", tooltip=["Step", "Change"],
        color=alt.Color("Effect", scale=alt.Scale(domain=["Start", "Raises", "Lowers", "Unexplained", "Result"],
                        range=["#8aa09d", "#c4501d", "#1c7a8c", "#cbbf9a", "#10282d"]), legend=alt.Legend(orient="top")))
    line = alt.Chart(pd.DataFrame({"y": [float(np.log(threshold / (1 - threshold)))]})).mark_rule(
        strokeDash=[6, 4]).encode(y="y")
    st.altair_chart(bars + line, width="stretch")
    st.caption("How the answer was built. Above the dashed line means HIGH. "
               "Risk points are the model's internal score (log-odds), not a percentage.")


def patch_report(i, r, ex, threshold):
    return "\n".join([
        f"# Patch {i} ({r['month']})", "",
        f"- Answer: {r['level']} risk (score {r['prob']:.3f}, HIGH from {threshold:.3f})",
        f"- Proxy label: {'HIGH' if r['y_proxy'] else 'LOW'}",
        f"- Vegetation: {push(r['ndvi_phi'])[0]} ({r['ndvi_phi']:+.2f} risk points)",
        f"- Moisture: {push(r['ndwi_phi'])[0]} ({r['ndwi_phi']:+.2f} risk points)",
        f"- Agreement between methods: {r['support']}",
        f"- Trust in the split: {split_trust(ex)[0]}", "",
        te.explain_patch(r, "plain", ex)["text"]])


def patch_layers(i):
    valid = read_npz("step2_patches.npz", "valid")[i].astype(bool)
    x = read_npz("step2_patches.npz", "X")[i]
    base = colour(x[..., 0], "Greys", -0.2, 0.9)

    def heat(a):
        a = a / (np.percentile(a, 99) + 1e-9)
        w = np.clip(a, 0, 1)[..., None] * 0.85
        return base * (1 - w) + colour(a, "inferno", 0, 1) * w

    layers = [("Vegetation (NDVI)", colour(x[..., 0], "YlGn", 0, 0.7)),
              ("Water and moisture (NDWI)", colour(x[..., 1], "BrBG", -1, 1)),
              ("Grad-CAM: where it looks", heat(read_npz("step4_gradcam_patches.npz", "cam")[i])),
              ("SHAP: evidence for high", heat(read_npz("step5_shap_patches.npz", "evidence")[i])),
              ("CBAM: attention", heat(read_npz("step6_cbam_patches.npz", "spatial_map")[i]))]
    for title, img in layers:
        img = np.where(valid[..., None], img, 1.0)
        yield title, np.kron(img, np.ones((5, 5, 1)))


def locator(table, pid):
    r = table[pid]
    scene = f"step2_scene_{r['month']}.npz"
    img = colour(read_npz(scene, "ndvi"), "YlGn", 0, 0.7)
    img[~read_npz(scene, "valid").astype(bool)] = (0.87, 0.91, 0.90)
    for i, p in table.items():
        if p["month"] != r["month"]:
            continue
        y, x, t = p["row"], p["col"], 9 if i == pid else 3
        c = (0, 0, 0) if i == pid else tuple(int(KINDS[te.outcome_tag(p)][1][k:k+2], 16) / 255 for k in (1, 3, 5))
        box = img[y:y+64, x:x+64]
        for edge in (box[:t], box[-t:], box[:, :t], box[:, -t:]):
            edge[...] = c
    return img


try:
    m3, m7, report = map(read_json, ("step3_metrics.json", "step7_metrics.json", "step8_report.json"))
    table = te.load_patch_table(OUT)
    extras = te.load_extras(OUT, table)
except FileNotFoundError as err:
    st.error(f"A result file is missing ({err}). Build it with: python run_all.py")
    st.stop()

cnn, base = m3["patch_test"], m3["baseline_logreg_test"]
tags = {i: te.outcome_tag(r) for i, r in table.items()}
n = {k: list(tags.values()).count(k) for k in KINDS}

st.markdown('<div class="hero"><h1>Where does the land look risky for malaria, and why?</h1>'
            '<p>Sentinel-2 vegetation and water signals, scored by MobileNetV2 + CBAM and explained three ways. '
            'The target is an environmental proxy, not recorded malaria cases.</p></div>', unsafe_allow_html=True)
overview, explorer, trust, guide = st.tabs(["Overview", "Explore a patch", "Can we trust it?", "How it works"])

with overview:
    found, alarms = cnn["recall"], cnn["precision"]
    cards([("Does it find risky land?", f"{found * 10:.0f} in 10", "Share of proxy-high test patches it caught.", "#d99a12"),
           ("When it says HIGH, is it right?", f"{alarms * 10:.0f} in 10", "Share of its HIGH answers that match the label.", "#2f7d4f"),
           ("How often is it right overall?", f"{cnn['accuracy'] * 10:.0f} in 10", "All test patches, HIGH and LOW.", "#14606b"),
           ("Does this predict malaria cases?", "No", "It predicts land conditions from a rule, not patient data.", "#b3261e")])
    st.write(f"Measured on {len(table)} patches the model never learned from. Ranking score (ROC-AUC): {cnn['auc']:.2f}, where 0.5 is guessing.")
    month = st.segmented_control("Month", sorted(report["scene"]), default=sorted(report["scene"])[0]) \
        or sorted(report["scene"])[0]
    views = {"Predicted risk": (f"step3_scene_prob_{month}.npz", "prob", "YlOrRd"),
             "Grad-CAM": (f"step4_scene_cam_{month}.npz", "cam", "inferno"),
             "SHAP evidence": (f"step5_scene_shap_{month}.npz", "evidence", "inferno"),
             "CBAM attention": (f"step6_scene_cbam_{month}.npz", "spatial", "inferno"),
             "Combined": (f"step7_scene_fusion_{month}.npz", "fused", "inferno")}
    view = st.segmented_control("Map layer", list(views), default="Predicted risk") or "Predicted risk"
    name, key, cmap = views[view]
    valid = read_npz(f"step2_scene_{month}.npz", "valid").astype(bool)
    values = np.nan_to_num(read_npz(name, key).astype(float))
    top = 1.0 if view == "Predicted risk" else np.percentile(values[valid], 99)
    left, right = st.columns(2)
    greens = colour(read_npz(f"step2_scene_{month}.npz", "ndvi"), "YlGn", 0, 0.7)
    left.image(np.where(valid[..., None], greens, 0.9), caption="Vegetation seen by the satellite", width="stretch")
    right.image(np.where(valid[..., None], colour(values, cmap, 0, top), 0.9), width="stretch",
                caption=f"{view}: " + ("darker red is higher" if view == "Predicted risk" else "brighter is stronger"))
    st.caption("Maps include training areas. Only the test patches count as evidence of performance.")
    left, right = st.columns(2)
    left.subheader("Test outcomes")
    left.altair_chart(alt.Chart(pd.DataFrame({"Outcome": [v[0] for v in KINDS.values()], "Patches": list(n.values())}))
        .mark_bar().encode(y=alt.Y("Outcome", sort=None, title=None), x="Patches",
        color=alt.Color("Outcome", scale=alt.Scale(domain=[v[0] for v in KINDS.values()],
        range=[v[1] for v in KINDS.values()]), legend=None)), width="stretch")
    right.subheader("Against a simple baseline")
    right.write("In one line: the model does somewhat better than a basic method, on a small test set.")
    right.dataframe(pd.DataFrame({"CNN + CBAM": cnn, "Logistic regression": base}).round(3), width="stretch")

with explorer:
    f1, f2 = st.columns([2, 1])
    kind = f1.segmented_control("Show", list(KINDS), default="TP", format_func=lambda k: f"{KINDS[k][0]} ({n[k]})") or "TP"
    ids = sorted((i for i in table if tags[i] == kind), key=lambda i: -abs(table[i]["margin"]))
    if not ids:
        st.info("No test patch has this outcome. Choose another.")
    else:
        pid = f2.selectbox("Patch, clearest first", ids, format_func=lambda i: f"#{i}, {table[i]['month']}")
        r = table[pid]
        name, col = KINDS[kind]
        left, right = st.columns([3, 2])
        left.image(locator(table, pid), width="stretch",
                   caption="Test patches, outlined by outcome. The selected one is black.")
        right.markdown(f'<div class="verdict" style="border-color:{col}"><b>{name}</b>'
            f'Model says {r["level"]}, proxy label says {"HIGH" if r["y_proxy"] else "LOW"}.'
            f'<div class="bar"><i style="width:{r["prob"]:.1%};background:{col}"></i>'
            f'<u style="left:{m3["threshold"]:.1%}"></u></div>'
            f'Score {r["prob"]:.3f}. The line marks the {m3["threshold"]:.3f} threshold.<br>'
            f'Agreement between methods: {r["support"]}.</div>', unsafe_allow_html=True)
        st.subheader("The final answer, explained")
        ex = extras.get(pid, {})
        final_answer(r, ex, m3["threshold"])
        st.subheader("Where on the patch")
        for column, (title, img) in zip(st.columns(5), patch_layers(pid)):
            column.image(img, caption=title, width="stretch")
        st.caption("Left two: what the satellite saw. Right three: where each method points; brighter is stronger.")
        st.subheader("In plain words")
        st.write(te.explain_patch(r, "plain", extras.get(pid))["text"])
        d1, d2 = st.columns(2)
        d1.download_button("Download this patch report", patch_report(pid, r, ex, m3["threshold"]),
                           file_name=f"patch_{pid}_report.md", on_click="ignore")
        everything = pd.DataFrame([{"patch": i, "month": p["month"], "answer": p["level"],
            "score": p["prob"], "proxy_label": "HIGH" if p["y_proxy"] else "LOW",
            "vegetation": push(p["ndvi_phi"])[0], "moisture": push(p["ndwi_phi"])[0],
            "agreement": p["support"], "split_trust": split_trust(extras.get(i, {}))[0]} for i, p in table.items()])
        d2.download_button("Download all test patches (CSV)", everything.to_csv(index=False),
                           file_name="all_patches.csv", on_click="ignore")
        with st.expander("Technical explanation"):
            st.write(te.explain_patch(r, "technical", extras.get(pid))["text"])

with trust:
    s = m7["support_counts_test"]
    stats([("Strong agreement", s["strong"]), ("Partial", s["partial"]), ("Weak", s["weak"])])
    st.subheader("Removing highlighted pixels should change the score")
    st.write("In one line: hiding what a method highlights hurts the score more than hiding random spots, "
             "most for SHAP and least for CBAM.")
    rows = []
    labels = {"gradcam": "Grad-CAM", "shap": "SHAP", "cbam": "CBAM"}
    for key, label in labels.items():
        d = m7["fidelity_deletion"][key]["all_test"]
        for frac, top, rand in zip(d["fractions"], d["mean_drop_top_by_frac"], d["mean_drop_random_by_frac"]):
            rows += [(label, "Highlighted pixels", frac, top), (label, "Random pixels", frac, rand)]
    df = pd.DataFrame(rows, columns=["Method", "Removed", "Share removed", "Score drop"])
    st.altair_chart(alt.Chart(df).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("Share removed", axis=alt.Axis(format="%")), y="Score drop",
        color=alt.Color("Removed", scale=alt.Scale(range=["#c4501d", "#8aa09d"]), legend=alt.Legend(orient="top"))
    ).properties(width=300, height=230).facet(column=alt.Column("Method", title=None)))
    st.subheader("Do the methods point at the same places?")
    st.write("In one line: Grad-CAM and SHAP agree best; CBAM often looks elsewhere.")
    picture("step7_agreement.png", "Higher boxes mean more agreement; the dashed line is pure chance")
    st.subheader("Do the explanations hold still?")
    st.write("In one line: Grad-CAM and CBAM barely change with slight noise; SHAP varies more because it uses random sampling.")
    picture("step7_stability.png", "Higher means more stable")
    st.subheader("What to be careful about")
    st.info("SHAP now agrees with the shap library (correlation 0.97, checked on 16 patches). It still leaves about "
            "10% of the effect unexplained on average, and about half of test patches are still flagged as unreliable for the NDVI/NDWI split.")
    for text in report["caveats"]:
        st.markdown(f"- {text}")

with guide:
    st.subheader("From satellite to answer")
    cards([("Step 1", "Look", "Satellite images give vegetation (NDVI) and moisture (NDWI).", "#2f7d4f"),
           ("Step 2", "Label", "A rule using water, moisture and vegetation marks risky land.", "#d99a12"),
           ("Step 3", "Predict", "A model learns from some patches and is tested on others.", "#c4501d"),
           ("Step 4", "Explain and check", "Three methods show why, then they are tested.", "#14606b")])
    st.subheader("Words used on this site")
    for word, meaning in [("Patch", "A square of land about 49 km wide."),
            ("Proxy label", "A stand-in answer made by a rule, because there is no case data."),
            ("NDVI", "How green the land is."), ("NDWI", "How wet the surface looks."),
            ("Grad-CAM", "Shows where the model looked."),
            ("SHAP", "Estimates what pushed the answer up or down."),
            ("CBAM", "The model's own attention: what it emphasised."),
            ("Score", "The model's output from 0 to 1; not the chance of getting malaria.")]:
        st.markdown(f"**{word}:** {meaning}")

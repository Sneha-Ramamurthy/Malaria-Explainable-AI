"""Reviewer dashboard. Every picture and number comes from outputs/, built from dataset/."""
import base64, io, json, sys
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import imsave

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
from src import text_explainer as te

st.set_page_config(page_title="Environmental risk explorer", layout="wide")

INK, TEAL, PAPER, TURMERIC, LATERITE, LEAF, VIOLET = (
    "#0B2A33", "#0F7C86", "#EEF4F1", "#F2B134", "#C2452D", "#2E7D4F", "#6B4C9A")
RISK = LinearSegmentedColormap.from_list("risk", ["#F6F0CE", TURMERIC, LATERITE, "#5E0F24"])
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

KINDS = {"TP": ("Correct high", LATERITE), "FP": ("False alarm", "#B7791F"),
         "FN": ("Missed high", VIOLET), "TN": ("Correct low", TEAL)}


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
    cells = "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def styled(chart):
    """One look for every chart."""
    return (chart.configure(font="Atkinson", background="transparent")
            .configure_axis(labelColor=INK, titleColor=INK, gridColor="#D3E0DB", domainColor=INK,
                            tickColor=INK, labelFontSize=15, titleFontSize=15)
            .configure_legend(labelColor=INK, titleColor=INK, labelFontSize=15)
            .configure_header(labelColor=INK, labelFontSize=17, labelFontWeight="bold")
            .configure_view(stroke=None))


def legend(cmap, low, high):
    stops = ", ".join("#%02x%02x%02x" % tuple(int(255 * c) for c in colormaps.get_cmap(cmap)(k / 8)[:3])
                      for k in range(9))
    st.markdown(f'<div class="scale"><span>{low}</span><i style="background:linear-gradient(90deg,{stops})"></i>'
                f'<span>{high}</span></div>', unsafe_allow_html=True)


@st.cache_data
def hero_map(month):
    """The predicted-risk map on a transparent background, as a data URI, plus its geographic extent."""
    valid = read_npz(f"step2_scene_{month}.npz", "valid").astype(bool)
    prob = np.nan_to_num(read_npz(f"step3_scene_prob_{month}.npz", "prob").astype(float))
    rgba = RISK(np.clip(prob, 0, 1))
    rgba[..., 3] = valid
    buf = io.BytesIO()
    imsave(buf, rgba, format="png")
    meta = read_json("step2_meta.json")
    dx, _, west, _, dy, north = meta["transform"][:6]
    height, width = meta["shape"]
    extent = (west, west + dx * width, north + dy * height, north)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), extent


def cards(items):
    """items: (question, short answer, one-line explanation, colour)."""
    body = "".join(f'<div class="answer" style="--mark:{c}"><p>{q}</p><b>{a}</b><span>{w}</span></div>'
                   for q, a, w, c in items)
    per_row = 3 if len(items) % 3 == 0 else len(items)
    st.markdown(f'<div class="answers n{per_row}">{body}</div>', unsafe_allow_html=True)


def push(value):
    """Plain words for a signed SHAP contribution (logit units)."""
    if abs(value) < 0.5:
        return "Barely mattered", "#7E948F"
    size = "strongly" if abs(value) >= 3 else "moderately" if abs(value) >= 1.5 else "slightly"
    return (f"Raised risk {size}", "#C2452D") if value > 0 else (f"Lowered risk {size}", "#0F7C86")


def split_trust(ex):
    share = ex.get("resid_share", 9)
    if share >= 1:
        return "Do not rely on it", "#A3231F", "The unexplained part is as big as the whole change."
    if share > 0.25:
        return "Rough guide only", "#B7791F", f"About {share:.0%} of the change is unexplained."
    return "Reasonably complete", "#2E7D4F", f"Only about {share:.0%} of the change is unexplained."


def final_answer(r, ex, threshold):
    veg, wet = r["ndvi_phi"], r["ndwi_phi"]
    agree = {"strong": ("Yes, mostly", "#2E7D4F"), "partial": ("Partly", "#B7791F"), "weak": ("No", "#A3231F")}[r["support"]]
    tested = r["logit_drop_delete_top20"] > r["logit_drop_delete_random20"]
    trust, tcol, twhy = split_trust(ex)
    cards([
        ("What is the answer?", f'{r["level"]} risk', f'Score {r["prob"]:.2f}; HIGH starts at {threshold:.2f}.',
         "#C2452D" if r["level"] == "HIGH" else "#0F7C86"),
        ("What did vegetation do?", push(veg)[0],
         f'Greener than {ex.get("ndvi_pct", 0):.0f}% of training patches.', push(veg)[1]),
        ("What did moisture do?", push(wet)[0],
         f'Wetter than {ex.get("ndwi_pct", 0):.0f}% of training patches.', push(wet)[1]),
        ("Do the three methods agree?", agree[0], "Whether they point at the same spots in this patch.", agree[1]),
        ("Do the highlighted spots matter?", "Yes" if tested else "Not clearly",
         "Based on hiding them versus hiding random spots.", "#2E7D4F" if tested else "#A3231F"),
        ("Can we trust the split?", trust, twhy, tcol)])
    start = ex.get("base", 0.0)
    steps = [("1. Typical patch", 0, start, "Start"), ("2. Vegetation", start, start + veg, None),
             ("3. Moisture", start + veg, start + veg + wet, None),
             ("4. Unexplained", start + veg + wet, ex.get("logit", start), "Unexplained"),
             ("5. This patch", 0, ex.get("logit", start), "Result")]
    df = pd.DataFrame([(n, a, b, k or ("Raises" if b > a else "Lowers"), round(b - a, 2)) for n, a, b, k in steps],
                      columns=["Step", "from", "to", "Effect", "Change"])
    bars = alt.Chart(df).mark_bar(size=54, cornerRadius=3).encode(
        x=alt.X("Step", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("from", title="Risk points"),
        y2="to", tooltip=["Step", "Change"],
        color=alt.Color("Effect", scale=alt.Scale(domain=["Start", "Raises", "Lowers", "Unexplained", "Result"],
                        range=["#7E948F", "#C2452D", "#0F7C86", "#cbbf9a", "#0B2A33"]), legend=alt.Legend(orient="top")))
    line = alt.Chart(pd.DataFrame({"y": [float(np.log(threshold / (1 - threshold)))]})).mark_rule(
        strokeDash=[6, 4]).encode(y="y")
    st.altair_chart(styled(bars + line), width="stretch", theme=None)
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
        img = np.where(valid[..., None], img, 0.93)
        yield title, np.kron(img, np.ones((5, 5, 1)))


def combined_patch(i):
    """Grad-CAM, SHAP and CBAM combined for one patch: the map used by the deletion test."""
    valid = read_npz("step2_patches.npz", "valid")[i].astype(bool)
    a = read_npz("step7_validation_patches.npz", "fused_all3")[i].astype(float)
    img = colour(a, "inferno", 0, 1)
    return np.kron(np.where(valid[..., None], img, 0.93), np.ones((8, 8, 1)))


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

months = sorted(report["scene"])
shown = months[:2]
maps = [hero_map(m) for m in shown]
west, east, south, north = maps[0][1]
pictures = "".join(f'<img src="{art}" alt="Predicted risk across western India, {m}">' for m, (art, _) in zip(shown, maps))
labels = "".join(f"<span>Predicted risk, {m}. Yellow is lower, dark red is higher. Includes training areas.</span>"
                 for m in shown)
st.markdown(
    '<header class="hero"><div class="pitch">'
    '<h1>Where does the land look risky for malaria, and why?</h1>'
    '<p>Sentinel-2 vegetation and water signals, scored by MobileNetV2 + CBAM and explained three ways.</p>'
    '<p class="warn">The target is an environmental proxy, not recorded malaria cases.</p>'
    '</div><figure>'
    f'<div class="frame"><div class="shot">{pictures}</div>'
    f'<span class="lat top">{north:.1f}° N</span><span class="lat bottom">{south:.1f}° N</span></div>'
    f'<div class="lon"><span>{west:.1f}° E</span><span>{east:.1f}° E</span></div>'
    f'<figcaption>{labels}</figcaption></figure></header>', unsafe_allow_html=True)
overview, explorer, trust, guide = st.tabs(["Overview", "Explore a patch", "Can we trust it?", "How it works"])

with overview:
    found, alarms = cnn["recall"], cnn["precision"]
    cards([("Does it find risky land?", f"{found * 10:.0f} in 10", "Share of proxy-high test patches it caught.", "#B7791F"),
           ("When it says HIGH, is it right?", f"{alarms * 10:.0f} in 10", "Share of its HIGH answers that match the label.", "#2E7D4F"),
           ("How often is it right overall?", f"{cnn['accuracy'] * 10:.0f} in 10", "All test patches, HIGH and LOW.", "#0F7C86"),
           ("Does this predict malaria cases?", "No", "It predicts land conditions from a rule, not patient data.", "#A3231F")])
    st.write(f"Measured on {len(table)} patches the model never learned from. Ranking score (ROC-AUC): {cnn['auc']:.2f}, where 0.5 is guessing.")
    st.subheader("The maps")
    pick_month, pick_layer = st.columns([1, 3])
    month = pick_month.segmented_control("Month", months, default=months[0]) or months[0]
    views = {"Predicted risk": (f"step3_scene_prob_{month}.npz", "prob", RISK),
             "Grad-CAM": (f"step4_scene_cam_{month}.npz", "cam", "inferno"),
             "SHAP evidence": (f"step5_scene_shap_{month}.npz", "evidence", "inferno"),
             "CBAM attention": (f"step6_scene_cbam_{month}.npz", "spatial", "inferno"),
             "Combined": (f"step7_scene_fusion_{month}.npz", "fused", "inferno")}
    view = pick_layer.segmented_control("Map layer", list(views), default="Predicted risk") or "Predicted risk"
    name, key, cmap = views[view]
    valid = read_npz(f"step2_scene_{month}.npz", "valid").astype(bool)
    values = np.nan_to_num(read_npz(name, key).astype(float))
    top = 1.0 if view == "Predicted risk" else np.percentile(values[valid], 99)
    left, right = st.columns(2)
    greens = colour(read_npz(f"step2_scene_{month}.npz", "ndvi"), "YlGn", 0, 0.7)
    left.image(np.where(valid[..., None], greens, 0.9), caption="Vegetation seen by the satellite", width="stretch")
    right.image(np.where(valid[..., None], colour(values, cmap, 0, top) if isinstance(cmap, str) else cmap(np.clip(values / top, 0, 1))[..., :3], 0.9),
                width="stretch", caption=view)
    with right:
        legend(cmap, "Lower" if view == "Predicted risk" else "Weaker", "Higher" if view == "Predicted risk" else "Stronger")
    with left:
        legend("YlGn", "Bare", "Green")
    st.caption("Maps include training areas. Only the test patches count as evidence of performance.")
    left, right = st.columns(2)
    left.subheader("Test outcomes")
    left.altair_chart(styled(alt.Chart(pd.DataFrame({"Outcome": [v[0] for v in KINDS.values()], "Patches": list(n.values())}))
        .mark_bar(size=26, cornerRadiusEnd=3).encode(y=alt.Y("Outcome", sort=None, title=None), x=alt.X("Patches", axis=alt.Axis(tickCount=7)),
        color=alt.Color("Outcome", scale=alt.Scale(domain=[v[0] for v in KINDS.values()],
        range=[v[1] for v in KINDS.values()]), legend=None)).properties(height=220)), width="stretch", theme=None)
    right.subheader("Against a simple baseline")
    gap = cnn["auc"] - base["auc"]
    ranking = ("about the same as" if abs(gap) < 0.02 else "better than" if gap > 0 else "worse than")
    right.write(f"It ranks patches {ranking} a basic method (AUC {cnn['auc']:.2f} against {base['auc']:.2f}). "
                f"At the chosen cut-off its F1 is {cnn['f1']:.2f} against {base['f1']:.2f}. The test set is small.")
    names = {"auc": "ROC-AUC", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"}
    rows = "".join(f"<tr><th>{v}</th><td>{cnn[k]:.3f}</td><td>{base[k]:.3f}</td></tr>" for k, v in names.items())
    right.markdown('<table class="compare"><tr><th>Measure</th><td>CNN + CBAM</td><td>Logistic regression</td></tr>'
                   f'{rows}</table>', unsafe_allow_html=True)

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
        left, right = st.columns([1, 1], gap="large")
        left.image(locator(table, pid), width="stretch",
                   caption="Test patches, outlined by outcome. The selected one is black.")
        right.markdown(f'<div class="verdict" style="border-color:{col}"><b>{name}</b>'
            f'Model says {r["level"]}, proxy label says {"HIGH" if r["y_proxy"] else "LOW"}.'
            f'<div class="bar"><i style="width:{r["prob"]:.1%};background:{col}"></i>'
            f'<u style="left:{m3["threshold"]:.1%}"></u></div>'
            f'Score {r["prob"]:.3f}. The line marks the {m3["threshold"]:.3f} threshold.<br>'
            f'Agreement between methods: {r["support"]}.</div>', unsafe_allow_html=True)
        right.subheader("In plain words")
        right.write(te.explain_patch(r, "plain", extras.get(pid))["text"])
        st.subheader("The final answer, explained")
        ex = extras.get(pid, {})
        final_answer(r, ex, m3["threshold"])
        st.subheader("Where on the patch")
        for column, (title, img) in zip(st.columns(5), patch_layers(pid)):
            column.image(img, caption=title, width="stretch")
        st.caption("Left two: what the satellite saw. Right three: where each method points; brighter is stronger.")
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
            words, picture = st.columns([2, 1], gap="large")
            text = te.explain_patch(r, "technical", extras.get(pid))["text"]
            words.markdown(text.replace("~", " / ").replace("\n", "\n\n"))
            picture.image(combined_patch(pid), width="stretch",
                          caption=f"Patch #{pid}: all three methods combined")
            with picture:
                legend("inferno", "Weaker", "Stronger")

with trust:
    s = m7["support_counts_test"]
    stats([("Strong agreement", s["strong"]), ("Partial", s["partial"]), ("Weak", s["weak"])])
    st.subheader("Removing highlighted pixels should change the score")
    drops = {k: float(np.mean(m7["fidelity_deletion"][k]["all_test"]["mean_drop_top_by_frac"]))
             for k in ("gradcam", "shap", "cbam")}
    nice = {"gradcam": "Grad-CAM", "shap": "SHAP", "cbam": "CBAM"}
    st.write(f"Averaged over all deletion sizes, hiding highlighted pixels costs the most score for "
             f"{nice[max(drops, key=drops.get)]} and the least for {nice[min(drops, key=drops.get)]}. "
             "Compare each red line with its grey random-pixel line.")
    rows = []
    labels = {"gradcam": "Grad-CAM", "shap": "SHAP", "cbam": "CBAM"}
    for key, label in labels.items():
        d = m7["fidelity_deletion"][key]["all_test"]
        for frac, top, rand in zip(d["fractions"], d["mean_drop_top_by_frac"], d["mean_drop_random_by_frac"]):
            rows += [(label, "Highlighted pixels", frac, top), (label, "Random pixels", frac, rand)]
    df = pd.DataFrame(rows, columns=["Method", "Removed", "Share removed", "Score drop"])
    top = float(df["Score drop"].max()) * 1.05
    for column, label in zip(st.columns(3), labels.values()):
        column.altair_chart(styled(alt.Chart(df[df["Method"] == label], title=label)
            .mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("Share removed", axis=alt.Axis(format="%")),
                y=alt.Y("Score drop", scale=alt.Scale(domain=[min(0.0, float(df["Score drop"].min())), top])),
                color=alt.Color("Removed", scale=alt.Scale(range=["#C2452D", "#7E948F"]),
                                legend=alt.Legend(orient="bottom", title=None)))
            .properties(height=260)), width="stretch", theme=None)
    st.subheader("Do the methods point at the same places?")
    st.write("Each bar shows how much two methods highlight the same pixels.")
    pairs = {"gradcam~shap": "Grad-CAM and SHAP", "gradcam~cbam": "Grad-CAM and CBAM", "shap~cbam": "SHAP and CBAM"}
    groups = {"all_test": "All test patches", "predicted_high": "Predicted high"}
    df = pd.DataFrame([(pairs[k], g, m7["spatial_agreement"][key][k]["top20_iou"]["mean"])
                       for key, g in groups.items() for k in pairs], columns=["Pair", "Patches", "Overlap"])
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Pair", sort=None, title=None), yOffset=alt.YOffset("Patches", sort=None),
        x=alt.X("Overlap", title="Mean overlap of each method's top 20% of pixels"),
        color=alt.Color("Patches", sort=None, scale=alt.Scale(range=["#9DB3AD", "#0F7C86"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Pair", "Patches", alt.Tooltip("Overlap", format=".2f")])
    chance = alt.Chart(pd.DataFrame({"x": [1 / 9]})).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(x="x")
    st.altair_chart(styled((bars + chance).properties(height=230)), width="stretch", theme=None)
    st.caption("Longer bars mean more agreement. The dashed line is what pure chance would give.")
    st.subheader("Do the explanations hold still?")
    st.write("The inputs get slight noise, then we check whether the highlighted pixels stay put. "
             "SHAP also varies from its own random sampling.")
    methods = {"gradcam": "Grad-CAM", "shap": "SHAP", "cbam": "CBAM", "fused_all3": "Combined"}
    df = pd.DataFrame([(v, m7["stability"][k]["top20_iou"]["mean"]) for k, v in methods.items()],
                      columns=["Method", "Overlap"])
    floor = m7["stability"]["shap_noise_floor_same_input_new_seed"]["top20_iou"]["mean"]
    bars = alt.Chart(df).mark_bar(size=26, cornerRadiusEnd=3, color="#0F7C86").encode(
        y=alt.Y("Method", sort=None, title=None),
        x=alt.X("Overlap", scale=alt.Scale(domain=[0, 1]), title="Overlap before and after noise"),
        tooltip=["Method", alt.Tooltip("Overlap", format=".2f")])
    text = bars.mark_text(align="left", dx=6, color="#0B2A33", fontSize=15).encode(
        text=alt.Text("Overlap", format=".2f"))
    mark = alt.Chart(pd.DataFrame({"x": [floor]})).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(x="x")
    st.altair_chart(styled((bars + text + mark).properties(height=220)), width="stretch", theme=None)
    st.caption(f"Higher means more stable. The dashed line ({floor:.2f}) is how much SHAP matches itself "
               "when only its random sampling changes.")
    st.subheader("What to be careful about")
    m5 = read_json("step5_metrics.json")
    check, fit = m5.get("shap_library_crosscheck") or {}, m5["completeness"]
    agreement = (f"Our SHAP agrees with the shap library (correlation {check['pearson']:.2f}, "
                 f"checked on {check['n']} patches)." if "pearson" in check else
                 "The comparison with the shap library did not run for these results.")
    unexplained = fit["mean_abs_err"] / max(fit["mean_abs_target"], 1e-9)
    flagged = np.mean([extras.get(i, {}).get("resid_share", 0) > 0.25 for i in table])
    st.info(f"{agreement} On average {unexplained:.0%} of the effect is left unexplained, and {flagged:.0%} of "
            "test patches have more than a quarter unexplained, so treat their NDVI/NDWI split with care.")
    for text in report["caveats"]:
        st.markdown(f"- {text}")

with guide:
    st.subheader("From satellite to answer")
    steps = [("Look", "Satellite images give vegetation (NDVI) and moisture (NDWI)."),
             ("Label", "A rule using water, moisture and vegetation marks risky land."),
             ("Predict", "A model learns from some patches and is tested on others."),
             ("Explain and check", "Three methods show why, then they are tested.")]
    st.markdown('<ol class="steps">' + "".join(f"<li><b>{a}</b><span>{b}</span></li>" for a, b in steps) + "</ol>",
                unsafe_allow_html=True)
    st.subheader("Words used on this site")
    words = [("Patch", "A square of land about 49 km wide."),
             ("Proxy label", "A stand-in answer made by a rule, because there is no case data."),
             ("NDVI", "How green the land is."), ("NDWI", "How wet the surface looks."),
             ("Grad-CAM", "Shows where the model looked."),
             ("SHAP", "Estimates what pushed the answer up or down."),
             ("CBAM", "The model's own attention: what it emphasised."),
             ("Score", "The model's output from 0 to 1; not the chance of getting malaria.")]
    st.markdown('<dl class="glossary">' + "".join(f"<div><dt>{w}</dt><dd>{m}</dd></div>" for w, m in words) + "</dl>",
                unsafe_allow_html=True)

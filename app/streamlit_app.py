"""Ứng dụng demo (mục 1.5.8): gợi ý Top-K cá nhân hóa + giải thích bằng đường đi trên KG.

Chạy:  streamlit run app/streamlit_app.py
Đọc kết quả đã tính sẵn của s1–s3 (top-K lưu sẵn cho từng user, tức là phục vụ theo lô — batch serving).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROC_DIR, RESULTS_FILE, read_jsonl  # noqa: E402
from explain import KGExplainer, entity_label  # noqa: E402
from s2_build_kg import VARIANTS  # noqa: E402

st.set_page_config(page_title="Gợi ý Video Games dựa trên KG", layout="wide")


@st.cache_data
def load_base():
    inter = pd.read_parquet(PROC_DIR / "interactions.parquet")
    items = pd.read_parquet(PROC_DIR / "items.parquet").set_index("item")
    triples = pd.read_parquet(PROC_DIR / "kg_triples.parquet")
    return inter, items, triples


@st.cache_data
def load_topk(path: str):
    return pd.read_parquet(path)


@st.cache_resource
def get_explainer(variant: str, emb_file: str | None, user: str):
    _, _, triples = load_base()
    tri = triples[triples["grp"].isin(VARIANTS.get(variant, VARIANTS["full"]))]
    if emb_file:
        return KGExplainer.from_kgcn_embeddings(tri, emb_file, users=[user])
    return KGExplainer(tri)


def pyvis_html(paths: list[dict], titles: dict) -> str | None:
    try:
        from pyvis.network import Network
    except ImportError:
        return None
    net = Network(height="420px", width="100%", directed=False, bgcolor="#ffffff", font_color="#191919")
    colors = {"item": "#257de0", "brand": "#f47230", "plat": "#00b894", "cat": "#f2a600", "price": "#6a4ce2"}
    for p in paths:
        for i, n in enumerate(p["nodes"]):
            kind = n.split("::")[0]
            role = " (gợi ý)" if i == 0 else " (đã thích)" if i == len(p["nodes"]) - 1 else ""
            net.add_node(n, label=entity_label(n, titles)[:40] + role, color=colors.get(kind, "#9c9c9c"),
                         shape="box" if kind == "item" else "ellipse")
        for i, r in enumerate(p["rels"]):
            net.add_edge(p["nodes"][i], p["nodes"][i + 1], label=r, color="#c2c2c2")
    return net.generate_html()


inter, items, triples = load_base()
titles = items["title"].to_dict()
runs = [r for r in read_jsonl(RESULTS_FILE) if r.get("topk_file") and Path(r["topk_file"]).exists()]
if not runs:
    st.error("Chưa có kết quả top-K. Hãy chạy s3_run_recbole.py trước.")
    st.stop()

st.sidebar.header("Cấu hình")
run_ids = [r["run_id"] for r in runs]
default = next((i for i, r in enumerate(runs) if r["model"] == "KGCN"), 0)
rid = st.sidebar.selectbox("Mô hình (lần chạy)", run_ids, index=default)
run = runs[run_ids.index(rid)]
topk = load_topk(run["topk_file"])
k = st.sidebar.slider("Số gợi ý K", 5, int(topk["rank"].max()), 10)
users = topk["user"].drop_duplicates().tolist()
user = st.sidebar.selectbox("Người dùng", users[:3000])
variant = run["dataset"].removeprefix("vg_") if run["dataset"].startswith("vg_") else "full"

hist = inter[(inter.user == user) & (inter.split != "test")].sort_values("ts", ascending=False)
truth = set(inter[(inter.user == user) & (inter.split == "test")]["item"])
recs = topk[(topk.user == user) & (topk["rank"] <= k)].sort_values("rank")

st.title("🎮 Hệ thống gợi ý cá nhân hóa dựa trên đồ thị tri thức")
st.caption(f"Mô hình: **{run['model']}** · dữ liệu: **{run['dataset']}** · seed {run['seed']}")

c1, c2 = st.columns([1, 2])
with c1:
    st.subheader(f"Lịch sử ({len(hist)} sản phẩm)")
    st.dataframe(pd.DataFrame({"sản phẩm": [titles.get(i, i) for i in hist["item"]],
                               "thương hiệu": [items["brand"].get(i) for i in hist["item"]],
                               "nền tảng": [items["platform"].get(i) for i in hist["item"]]}),
                 hide_index=True, use_container_width=True)
    st.markdown(f"**Sản phẩm thật sự tương tác tiếp theo (test):** {', '.join(titles.get(i, i) for i in truth)}")

ex = get_explainer(variant, run.get("emb_file"), user)
with c2:
    st.subheader(f"Top-{k} gợi ý")
    rows, all_paths = [], {}
    for it in recs["item"]:
        paths = ex.find_paths(user, hist["item"].tolist(), it, top_n=2)
        all_paths[it] = paths
        rows.append({"": "✅" if it in truth else "", "sản phẩm": titles.get(it, it),
                     "thương hiệu": items["brand"].get(it), "nền tảng": items["platform"].get(it),
                     "giải thích": KGExplainer.to_text(paths[0], titles) if paths else "(không có đường đi ≤ 3 bước)"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    hit = len(set(recs["item"]) & truth)
    st.metric("Trúng trong top-K", f"{hit}/{len(truth)}")

st.subheader("Đồ thị giải thích")
pick = st.selectbox("Chọn sản phẩm được gợi ý", recs["item"].tolist(), format_func=lambda i: titles.get(i, i))
paths = all_paths.get(pick, [])
if not paths:
    st.info("Không tìm thấy đường đi ≤ 3 bước trên KG cho gợi ý này.")
else:
    for p in paths:
        st.write("• " + KGExplainer.to_text(p, titles) + f"  _(độ dài {p['hops']}, điểm quan hệ {p['score']:.3f})_")
    html = pyvis_html(paths, titles)
    if html:
        st.components.v1.html(html, height=440)
    if run.get("emb_file") and user in ex.user_rel_weight:
        w = pd.Series(ex.user_rel_weight[user]).sort_values(ascending=False).rename("π_u(r)")
        st.caption("Mức quan trọng của từng quan hệ với người dùng này (softmax của u·r, công thức 1.7)")
        st.bar_chart(w)

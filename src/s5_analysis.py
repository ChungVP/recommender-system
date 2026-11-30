"""Bước 5: phân tích kết quả -> bảng (CSV + Markdown) và hình (PNG) cho mục 1.5 của báo cáo.

Mọi độ đo được tính LẠI từ tệp top-K bằng evaluator chung (src/evaluator.py), nên RecBole và ALS
được chấm hoàn toàn giống nhau; cột 'recbole_ndcg@10' để kiểm tra chéo với số RecBole tự báo.

Sinh ra (outputs/tables, outputs/figures):
  1.4.1  data_stats.md, fig_degree.png                    — thống kê dữ liệu, KG
  1.5.2  main_results.*, fig_main_ndcg.png, significance.*  — so sánh mô hình (mean ± std qua seed) + kiểm định
  1.5.3  ablation.*, fig_ablation.png                     — loại bỏ từng nhóm quan hệ KG
  1.5.4  sparsity_groups.*, longtail.*, fig_sparsity.png, fig_longtail.png
  1.5.5  sensitivity.*, fig_sens_ndcg.png, fig_sens_time.png
  1.5.6  efficiency.*                                     — thời gian/tham số/bộ nhớ (scalability: s6)
  1.5.7  error_analysis.*                                 — phân tích lỗi
         explain_coverage.*                               — độ phủ giải thích theo biến thể KG
  SUMMARY.md gom toàn bộ bảng.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import (EMB_DIR, FIG_DIR, PROC_DIR, RESULTS_FILE, TABLE_DIR, ensure_dirs, log, read_json,
                    read_jsonl)
from evaluator import evaluate_topk, popularity_info
from explain import KGExplainer, explanation_coverage
from plotstyle import AXIS, NEUTRAL, SERIES, TEXT2, color_map, save, setup

KG_MODELS = {"KGCN", "KGNNLS", "KGAT", "KGIN", "CKE", "RippleNet", "CFKG", "KTUP", "MKR", "MCCLK"}
METRICS_MAIN = ["ndcg@10", "hit@10", "mrr@10", "ndcg@20", "hit@20"]
METRICS_BEYOND = ["coverage@10", "gini@10", "avg_pop@10", "tail_pct@10", "tail_recall@10"]
SUMMARY_PARTS: list[tuple[str, str]] = []


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main-tag", default="main")
    p.add_argument("--sens-tag", default="sens")
    p.add_argument("--explain-users", type=int, default=1000)
    return p.parse_args()


# ----------------------------------------------------------------------------- tiện ích
def to_md(df: pd.DataFrame, floatfmt=".4f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return df.to_string(index=False)


def emit(name: str, df: pd.DataFrame, title: str):
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    md = to_md(df)
    (TABLE_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    SUMMARY_PARTS.append((title, md))
    log(f"Bảng {name}: {len(df)} dòng")


def run_label(r: dict) -> str:
    lab = r["model"]
    if r["model"] in KG_MODELS:
        lab += f"[{r['dataset'].removeprefix('vg_')}]"
    p = {k: v for k, v in (r.get("params") or {}).items() if k in ("aggregator",)}
    if p:
        lab += "-" + "-".join(str(v) for v in p.values())
    return lab


def mean_std(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    out = g[cols].mean().add_suffix("")
    sd = g[cols].std(ddof=1).fillna(0)
    res = pd.DataFrame(index=out.index)
    for c in cols:
        res[c] = out[c]
        res[c + "_std"] = sd[c]
    res["n_seeds"] = g.size()
    return res.reset_index()


# ----------------------------------------------------------------------------- dữ liệu
def load_data():
    inter = pd.read_parquet(PROC_DIR / "interactions.parquet")
    train = inter[inter.split == "train"]
    history = {u: g.tolist() for u, g in inter[inter.split != "test"].groupby("user")["item"]}
    test = inter[inter.split == "test"][["user", "item"]]
    pop, tail = popularity_info(train)
    n_items = inter["item"].nunique()
    user_train_cnt = train.groupby("user").size()
    return inter, train, test, history, pop, tail, n_items, user_train_cnt


def evaluate_runs(runs, test, pop, tail, n_items):
    rows, per_user = [], {}
    for r in runs:
        if not r.get("topk_file"):
            continue
        try:
            topk = pd.read_parquet(r["topk_file"])
        except FileNotFoundError:
            log(f"Thiếu tệp top-K: {r['topk_file']}")
            continue
        s, pu = evaluate_topk(topk, test, ks=[10, 20], item_pop=pop, n_items=n_items, tail_items=tail)
        per_user[r["run_id"]] = pu.set_index("user")
        row = {"run_id": r["run_id"], "label": run_label(r), "model": r["model"], "dataset": r["dataset"],
               "tag": r["tag"], "seed": r["seed"], "params": json.dumps(r.get("params") or {}, sort_keys=True),
               **{k: s.get(k) for k in METRICS_MAIN + METRICS_BEYOND},
               "recbole_ndcg@10": (r.get("test_recbole") or {}).get("ndcg@10"),
               "train_time_s": r.get("train_time_s"), "epochs": r.get("epochs"),
               "time_per_epoch_s": r.get("time_per_epoch_s"), "test_eval_time_s": r.get("test_eval_time_s"),
               "n_params": r.get("n_params"), "peak_gpu_mem_mb": r.get("peak_gpu_mem_mb")}
        rows.append(row)
    return pd.DataFrame(rows), per_user


# ----------------------------------------------------------------------------- 1.4.1
def data_stats():
    parts = []
    s1 = TABLE_DIR / "s1_stats.json"
    if s1.exists():
        st = read_json(s1)
        df = pd.DataFrame(st["steps"])
        emit("data_steps", df, "Bảng: số dòng/người dùng/sản phẩm sau từng bước tiền xử lý (Spark)")
        parts.append(st)
    s2 = TABLE_DIR / "s2_stats.json"
    if s2.exists():
        st = read_json(s2)
        q = st["meta_quality"]
        emit("meta_quality", pd.DataFrame([{"chỉ số": k, "giá trị": v} for k, v in q.items()]),
             "Bảng: chất lượng metadata trước/sau làm sạch")
        emit("kg_stats", pd.DataFrame(st["kg_stats"]).fillna(0), "Bảng: thống kê các biến thể KG")

    du, di = TABLE_DIR / "deg_user.csv", TABLE_DIR / "deg_item.csv"
    if du.exists() and di.exists():
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, path, col, title in ((axes[0], du, "n_users", "Người dùng"), (axes[1], di, "n_items", "Sản phẩm")):
            d = pd.read_csv(path)
            ax.scatter(d["train_interactions"], d[col], s=12, color=SERIES[0], edgecolor="white", linewidth=0.5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Số tương tác trong tập train")
            ax.set_ylabel("Số lượng")
            ax.set_title(f"Phân phối số tương tác — {title}", loc="left")
        save(fig, FIG_DIR / "fig_degree.png")


# ----------------------------------------------------------------------------- 1.5.2
def main_results(ev: pd.DataFrame, per_user: dict, main_tag: str):
    # bảng chính: chỉ dataset không KG + 2 biến thể KG chính (các biến thể còn lại nằm ở bảng ablation)
    m = ev[(ev.tag == main_tag) & ev.dataset.isin(["vg", "vg_attr", "vg_full"])]
    if m.empty:
        log("Chưa có lần chạy tag main")
        return None
    cols = METRICS_MAIN + METRICS_BEYOND + ["recbole_ndcg@10"]
    res = mean_std(m, "label", cols).sort_values("ndcg@10", ascending=False)
    show = res[["label", "n_seeds"] + [c for c in res.columns if c not in ("label", "n_seeds")]]
    emit("main_results", show, "Bảng: so sánh các mô hình trên tập test (mean ± std qua các seed)")

    eff = mean_std(m, "label", ["train_time_s", "epochs", "time_per_epoch_s", "test_eval_time_s",
                                "n_params", "peak_gpu_mem_mb"])
    emit("efficiency", eff[["label", "train_time_s", "epochs", "time_per_epoch_s", "test_eval_time_s",
                            "n_params", "peak_gpu_mem_mb"]],
         "Bảng: chi phí tính toán (thời gian huấn luyện, suy luận, số tham số, bộ nhớ GPU đỉnh)")

    # hình: NDCG@10 theo mô hình, KG vs không KG
    import matplotlib.pyplot as plt
    r = res.sort_values("ndcg@10")
    is_kg = r["label"].str.contains(r"\[")
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(r) + 1.2))
    colors = np.where(is_kg, SERIES[1], SERIES[0])
    ax.barh(r["label"], r["ndcg@10"], xerr=r["ndcg@10_std"], color=colors, height=0.6,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    for y, (v, s) in enumerate(zip(r["ndcg@10"], r["ndcg@10_std"])):
        ax.text(v + s + r["ndcg@10"].max() * 0.01, y, f"{v:.4f}", va="center", fontsize=8, color=TEXT2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("NDCG@10 (test, trung bình qua seed; thanh lỗi = độ lệch chuẩn)")
    ax.set_title("So sánh mô hình — NDCG@10", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Không dùng KG"), Patch(color=SERIES[1], label="Dùng KG")],
              loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    save(fig, FIG_DIR / "fig_main_ndcg.png")

    fig, ax = plt.subplots(figsize=(7, 0.38 * len(r) + 1.2))
    ax.barh(r["label"], r["hit@10"], xerr=r["hit@10_std"], color=colors, height=0.6,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("HitRate@10 = Recall@10 (leave-one-out)")
    ax.set_title("So sánh mô hình — HitRate@10", loc="left")
    save(fig, FIG_DIR / "fig_main_hit.png")

    # kiểm định: mô hình KG tốt nhất vs từng baseline không KG
    labels_kg = [lab for lab in res["label"] if "[" in lab]
    labels_base = [lab for lab in res["label"] if "[" not in lab]
    if not labels_kg or not labels_base:
        return res
    best_kg = labels_kg[0]

    def user_avg(label):
        ids = m[m.label == label]["run_id"]
        return pd.concat([per_user[i]["ndcg@10"] for i in ids], axis=1).mean(axis=1)

    a = user_avg(best_kg)
    rows = []
    for b_lab in labels_base:
        b = user_avg(b_lab)
        a2, b2 = a.align(b, join="inner")
        t = stats.ttest_rel(a2, b2)
        try:
            w = stats.wilcoxon(a2, b2, zero_method="zsplit")
            wp = w.pvalue
        except ValueError:
            wp = np.nan
        rows.append({"mô hình KG": best_kg, "baseline": b_lab, "NDCG@10 KG": a2.mean(),
                     "NDCG@10 baseline": b2.mean(), "cải thiện %": 100 * (a2.mean() / b2.mean() - 1)
                     if b2.mean() else np.nan, "p (t-test cặp)": t.pvalue, "p (Wilcoxon)": wp,
                     "user KG thắng": int((a2 > b2).sum()), "user KG thua": int((a2 < b2).sum())})
    emit("significance", pd.DataFrame(rows),
         f"Bảng: kiểm định thống kê theo từng user (NDCG@10) — {best_kg} so với các baseline")
    return res


def pick_focus(res: pd.DataFrame) -> list[str]:
    """≤ 4 mô hình cho hình nhóm: MF tốt nhất, LightGCN, KG tốt nhất trên attr và trên full."""
    labs = list(res["label"])
    focus = []
    mf = [x for x in labs if x in ("BPR", "ALS", "ItemKNN")]
    if mf:
        focus.append(mf[0])
    if "LightGCN" in labs:
        focus.append("LightGCN")
    for key in ("[attr]", "[full]"):
        cand = [x for x in labs if x.endswith(key)] or [x for x in labs if key in x]
        if cand:
            focus.append(cand[0])
    if "Pop" in labs and len(focus) < 4:
        focus.insert(0, "Pop")
    return focus[:4]


def grouped_bar(df: pd.DataFrame, group_col: str, label_col: str, value_col: str, order_labels, title, xlabel,
                path):
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(df[group_col]))
    cmap = color_map(order_labels)
    n = len(order_labels)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(groups) + 1), 3.6))
    x = np.arange(len(groups))
    for i, lab in enumerate(order_labels):
        sub = df[df[label_col] == lab].set_index(group_col).reindex(groups)
        ax.bar(x + (i - (n - 1) / 2) * width, sub[value_col], width=width * 0.92, color=cmap[lab], label=lab)
    ax.set_xticks(x, [str(g) for g in groups])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(value_col.replace("ndcg", "NDCG").replace("hit", "HitRate"))
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(4, n), loc="upper left", bbox_to_anchor=(0, -0.18))
    save(fig, path)


# ----------------------------------------------------------------------------- 1.5.4
def sparsity_and_longtail(ev, per_user, res, user_train_cnt, test, tail, main_tag):
    m = ev[ev.tag == main_tag]
    if m.empty or res is None:
        return
    groups = pd.qcut(user_train_cnt, q=4, duplicates="drop")
    names = {c: f"{int(np.floor(c.left)) + 1}–{int(c.right)} t.tác" for c in groups.cat.categories}
    gname = groups.map(names).astype(str)
    gsize = gname.value_counts()
    rows = []
    for lab, sub in m.groupby("label"):
        pu = pd.concat([per_user[i]["ndcg@10"] for i in sub["run_id"]], axis=1).mean(axis=1)
        hit = pd.concat([per_user[i]["hit@10"] for i in sub["run_id"]], axis=1).mean(axis=1)
        d = pd.DataFrame({"ndcg@10": pu, "hit@10": hit}).join(gname.rename("nhóm user"), how="inner")
        for g, gg in d.groupby("nhóm user", observed=True):
            rows.append({"label": lab, "nhóm user": g, "số user": int(gsize.get(g, 0)),
                         "ndcg@10": gg["ndcg@10"].mean(), "hit@10": gg["hit@10"].mean()})
    sp = pd.DataFrame(rows)
    order = [names[c] for c in groups.cat.categories]
    sp["nhóm user"] = pd.Categorical(sp["nhóm user"], order, ordered=True)
    sp = sp.sort_values(["nhóm user", "ndcg@10"], ascending=[True, False])
    emit("sparsity_groups", sp, "Bảng: hiệu quả theo nhóm người dùng (số tương tác train, chia theo tứ phân vị)")
    focus = pick_focus(res)
    grouped_bar(sp[sp.label.isin(focus)].assign(**{"nhóm user": sp["nhóm user"].astype(str)}),
                "nhóm user", "label", "ndcg@10", focus,
                "NDCG@10 theo mức độ thưa của người dùng", "Nhóm người dùng theo số tương tác train",
                FIG_DIR / "fig_sparsity.png")

    # đuôi dài: tỉ lệ trúng trên các cặp test có item phổ biến (head) vs ít phổ biến (tail)
    t = test.assign(nhóm=np.where(test["item"].isin(tail), "tail (80% item ít phổ biến)", "head (20% item phổ biến)"))
    rows = []
    for lab, sub in m.groupby("label"):
        hit = pd.concat([per_user[i]["hit@10"] for i in sub["run_id"]], axis=1).mean(axis=1)
        d = t.set_index("user").join(hit.rename("hit"), how="inner")
        for g, gg in d.groupby("nhóm"):
            rows.append({"label": lab, "nhóm item": g, "số cặp test": len(gg), "hit@10": gg["hit"].mean()})
    lt = pd.DataFrame(rows).sort_values(["nhóm item", "hit@10"], ascending=[True, False])
    emit("longtail", lt, "Bảng: tỉ lệ trúng @10 theo nhóm độ phổ biến của item kiểm tra")
    grouped_bar(lt[lt.label.isin(focus)], "nhóm item", "label", "hit@10", focus,
                "HitRate@10 với item phổ biến và item đuôi dài", "Nhóm item kiểm tra",
                FIG_DIR / "fig_longtail.png")


# ----------------------------------------------------------------------------- 1.5.3
def ablation(ev, main_tag):
    a = ev[(ev.tag == main_tag) & (ev.model == "KGCN")]
    a = a[a["params"].apply(lambda p: "aggregator" not in json.loads(p))]
    if a.empty:
        return
    res = mean_std(a, "dataset", ["ndcg@10", "hit@10", "coverage@10", "tail_recall@10"])
    res["biến thể KG"] = res["dataset"].str.removeprefix("vg_")
    res = res.sort_values("ndcg@10", ascending=False)
    emit("ablation", res[["biến thể KG", "n_seeds", "ndcg@10", "ndcg@10_std", "hit@10", "hit@10_std",
                          "coverage@10", "tail_recall@10"]],
         "Bảng: ablation — KGCN với các biến thể KG (loại bỏ từng nhóm quan hệ)")
    import matplotlib.pyplot as plt
    r = res.sort_values("ndcg@10")
    base = ev[(ev.tag == main_tag) & (ev.label == "LightGCN")]["ndcg@10"].mean()
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(r) + 1.2))
    ax.barh(r["biến thể KG"], r["ndcg@10"], xerr=r["ndcg@10_std"], color=SERIES[1], height=0.6,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    if not np.isnan(base):
        ax.axvline(base, color=AXIS, linestyle="--", linewidth=1.2)
        ax.text(base, len(r) - 0.4, " LightGCN (không KG)", color=TEXT2, fontsize=8, va="bottom")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("NDCG@10 (test)")
    ax.set_title("Ablation KG — KGCN với từng biến thể đồ thị", loc="left")
    save(fig, FIG_DIR / "fig_ablation.png")


# ----------------------------------------------------------------------------- 1.5.5
def sensitivity(runs, ev, sens_tag):
    s = ev[ev.tag == sens_tag].copy()
    if s.empty:
        return
    # điểm K=8, H=1 (cấu hình mặc định trong configs/models/KGCN.yaml) = lần chạy KGCN[attr] chính -> không chạy lại
    base = ev[(ev.tag == "main") & (ev.model == "KGCN") & (ev.dataset == "vg_attr")].copy()
    base = base[base["params"].apply(lambda p: not {"aggregator", "neighbor_sample_size", "n_iter"} & set(json.loads(p)))]
    if len(base):
        base["params"] = base["params"].apply(
            lambda p: json.dumps({**json.loads(p), "neighbor_sample_size": 8, "n_iter": 1}, sort_keys=True))
        s = pd.concat([s, base], ignore_index=True)
    params = s["params"].apply(json.loads)
    keys = sorted({k for p in params for k in p})
    for k in keys:
        s[k] = params.apply(lambda p: p.get(k))
    res = s.groupby(keys + ["dataset"], dropna=False).agg(
        ndcg10=("ndcg@10", "mean"), hit10=("hit@10", "mean"), time_per_epoch_s=("time_per_epoch_s", "mean"),
        test_eval_time_s=("test_eval_time_s", "mean"), peak_gpu_mem_mb=("peak_gpu_mem_mb", "mean"),
        n=("seed", "size")).reset_index()
    emit("sensitivity", res, "Bảng: độ nhạy siêu tham số của KGCN")
    if "neighbor_sample_size" in keys and "n_iter" in keys:
        import matplotlib.pyplot as plt
        hs = sorted(res["n_iter"].dropna().unique())
        cmap = color_map([f"H = {int(h)}" for h in hs])
        for col, fname, ylabel, title in (
                ("ndcg10", "fig_sens_ndcg.png", "NDCG@10 (test)", "Độ nhạy theo K và H — chất lượng"),
                ("time_per_epoch_s", "fig_sens_time.png", "Thời gian / epoch (s)", "Độ nhạy theo K và H — chi phí")):
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            for h in hs:
                d = res[res.n_iter == h].groupby("neighbor_sample_size")[col].mean().sort_index()
                lab = f"H = {int(h)}"
                ax.plot(d.index, d.values, marker="o", color=cmap[lab], label=lab)
                ax.annotate(lab, (d.index[-1], d.values[-1]), xytext=(4, 0), textcoords="offset points",
                            color=TEXT2, fontsize=8, va="center")
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(res["neighbor_sample_size"].unique()),
                          [str(int(v)) for v in sorted(res["neighbor_sample_size"].unique())])
            ax.set_xlabel("K — số hàng xóm lấy mẫu")
            ax.set_ylabel(ylabel)
            ax.set_title(title, loc="left")
            ax.legend()
            save(fig, FIG_DIR / fname)


# ----------------------------------------------------------------------------- giải thích + lỗi
def explain_and_errors(runs, ev, per_user, history, test, main_tag, n_users):
    try:
        triples = pd.read_parquet(PROC_DIR / "kg_triples.parquet")
    except Exception as e:  # noqa: BLE001
        log(f"Bỏ qua giải thích (không đọc được KG): {e}")
        return
    from s2_build_kg import VARIANTS
    rows = []
    kgcn = [r for r in runs if r["model"] == "KGCN" and r["tag"] == main_tag and r.get("topk_file")
            and "aggregator" not in (r.get("params") or {})]
    seen = set()
    for r in kgcn:
        if r["dataset"] in seen:
            continue
        seen.add(r["dataset"])
        variant = r["dataset"].removeprefix("vg_")
        tri = triples[triples["grp"].isin(VARIANTS.get(variant, []))]
        topk = pd.read_parquet(r["topk_file"])
        users = topk["user"].drop_duplicates().sample(min(n_users, topk["user"].nunique()), random_state=0)
        topk = topk[topk["user"].isin(set(users))]
        if r.get("emb_file"):
            ex = KGExplainer.from_kgcn_embeddings(tri, r["emb_file"], users=list(users))
        else:
            ex = KGExplainer(tri)
        cov = explanation_coverage(ex, topk, history, k=10, max_users=None)
        rels = cov.pop("relations_on_best_path")
        top_rels = ", ".join(f"{k}:{v}" for k, v in list(rels.items())[:5])
        rows.append({"biến thể KG": variant, **cov, "quan hệ hay gặp trên đường giải thích": top_rels})
    if rows:
        emit("explain_coverage", pd.DataFrame(rows),
             "Bảng: độ phủ giải thích — % gợi ý top-10 có đường đi trên KG ≤ 1/2/3 bước")

    # phân tích lỗi cho KGCN tốt nhất
    m = ev[(ev.tag == main_tag) & (ev.model == "KGCN")]
    if m.empty:
        return
    best_ds = m.groupby("dataset")["ndcg@10"].mean().idxmax()
    rid = m[m.dataset == best_ds]["run_id"].iloc[0]
    pu = per_user[rid]
    variant = best_ds.removeprefix("vg_")
    tri = triples[triples["grp"].isin(VARIANTS.get(variant, []))]
    deg = pd.concat([tri["head"], tri["tail"]]).value_counts()
    t = test.copy()
    t["kg_degree"] = ("item::" + t["item"]).map(deg).fillna(0).astype(int)
    t["có cạnh KG"] = np.where(t["kg_degree"] > 0, "có", "không")
    t = t.set_index("user").join(pu["hit@10"], how="inner")
    err = t.groupby("có cạnh KG").agg(số_cặp=("hit@10", "size"), hit10=("hit@10", "mean")).reset_index()
    err.insert(0, "phân tích", f"item test có/không có cạnh trong KG ({best_ds})")
    rows = [err]
    if "LightGCN" in set(ev.label):
        lg = ev[(ev.tag == main_tag) & (ev.label == "LightGCN")]["run_id"].iloc[0]
        a, b = pu["ndcg@10"].align(per_user[lg]["ndcg@10"], join="inner")
        rows.append(pd.DataFrame([{"phân tích": "KGCN vs LightGCN (từng user)",
                                   "có cạnh KG": "KGCN thắng / thua / hòa",
                                   "số_cặp": f"{(a > b).sum()} / {(a < b).sum()} / {(a == b).sum()}",
                                   "hit10": np.nan}]))
    zero = (pu["hit@10"] == 0).mean()
    rows.append(pd.DataFrame([{"phân tích": "tỉ lệ user KHÔNG trúng gợi ý nào @10",
                               "có cạnh KG": f"{zero:.1%} trên {len(pu)} user",
                               "số_cặp": int((pu["hit@10"] == 0).sum()), "hit10": np.nan}]))
    emit("error_analysis", pd.concat(rows, ignore_index=True), "Bảng: phân tích lỗi của KGCN")


def main():
    args = parse_args()
    ensure_dirs()
    setup()
    runs = list({r["run_id"]: r for r in read_jsonl(RESULTS_FILE)}.values())   # chạy lại -> giữ bản mới nhất
    log(f"Đọc {len(runs)} lần chạy từ {RESULTS_FILE}")
    data_stats()
    inter, train, test, history, pop, tail, n_items, user_train_cnt = load_data()
    ev, per_user = evaluate_runs(runs, test, pop, tail, n_items)
    if ev.empty:
        log("Chưa có top-K nào để phân tích.")
    else:
        ev.to_csv(TABLE_DIR / "all_runs_eval.csv", index=False)
        res = main_results(ev, per_user, args.main_tag)
        ablation(ev, args.main_tag)
        sparsity_and_longtail(ev, per_user, res, user_train_cnt, test, tail, args.main_tag)
        sensitivity(runs, ev, args.sens_tag)
        explain_and_errors(runs, ev, per_user, history, test, args.main_tag, args.explain_users)
    scal = TABLE_DIR / "scalability.md"
    if scal.exists():
        SUMMARY_PARTS.append(("Bảng: khả năng mở rộng của pipeline Spark", scal.read_text(encoding="utf-8")))
    with open(TABLE_DIR / "SUMMARY.md", "w", encoding="utf-8") as f:
        f.write("# Tổng hợp kết quả thực nghiệm\n\n")
        for title, md in SUMMARY_PARTS:
            f.write(f"## {title}\n\n{md}\n\n")
    log(f"Xong. Xem {TABLE_DIR / 'SUMMARY.md'} và thư mục {FIG_DIR}")


if __name__ == "__main__":
    main()

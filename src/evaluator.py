"""Evaluator DÙNG CHUNG cho mọi mô hình (RecBole và Spark ALS) — công thức (1.15)–(1.19).

Đầu vào:
  topk  : DataFrame [user, rank(1..K), item]  — danh sách đã loại item trong lịch sử (train+valid)
  truth : DataFrame [user, item]              — item đúng của từng user ở tập kiểm tra
Đầu ra:
  summary  : dict độ đo trung bình (Precision/Recall/Hit/NDCG/MRR @K + độ phủ, độ phổ biến, Gini, đuôi dài)
  per_user : DataFrame độ đo theo từng user (dùng cho kiểm định thống kê và phân tích theo nhóm)

Lưu ý: với chia leave-one-out (|T(u)| = 1) thì Recall@K = HitRate@K và Precision@K = Hit@K / K.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _gini(counts: np.ndarray) -> float:
    """Gini của số lần mỗi item được gợi ý (0 = đều tuyệt đối, 1 = dồn vào 1 item)."""
    x = np.sort(counts.astype(float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * x) / (n * x.sum()))


def evaluate_topk(topk: pd.DataFrame, truth: pd.DataFrame, ks: Iterable[int] = (10, 20),
                  item_pop: pd.Series | None = None, n_items: int | None = None,
                  tail_items: set | None = None) -> tuple[dict, pd.DataFrame]:
    ks = sorted(ks)
    kmax = ks[-1]
    topk = topk[topk["rank"] <= kmax].sort_values(["user", "rank"])
    truth_sets = truth.groupby("user")["item"].agg(set)
    rec_lists = topk.groupby("user")["item"].agg(list)

    users = truth_sets.index
    n_missing = int((~users.isin(rec_lists.index)).sum())
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))           # 1/log2(i+1), i = 1..K
    idcg_cum = np.cumsum(discounts)

    rows = []
    for u in users:
        T = truth_sets[u]
        recs = rec_lists.get(u, [])
        rel = np.array([1.0 if it in T else 0.0 for it in recs[:kmax]])
        rel = np.pad(rel, (0, kmax - len(rel)))
        row = {"user": u, "n_truth": len(T)}
        for k in ks:
            r = rel[:k]
            hits = r.sum()
            dcg = float((r * discounts[:k]).sum())
            idcg = float(idcg_cum[min(len(T), k) - 1])
            first = np.flatnonzero(r)
            row[f"precision@{k}"] = hits / k
            row[f"recall@{k}"] = hits / len(T)
            row[f"hit@{k}"] = float(hits > 0)
            row[f"ndcg@{k}"] = dcg / idcg if idcg > 0 else 0.0
            row[f"mrr@{k}"] = 1.0 / (first[0] + 1) if len(first) else 0.0
        rows.append(row)
    per_user = pd.DataFrame(rows)

    summary = {c: float(per_user[c].mean()) for c in per_user.columns if "@" in c}
    summary["n_users_eval"] = len(per_user)
    summary["n_users_without_recs"] = n_missing

    for k in ks:
        rk = topk[topk["rank"] <= k]
        counts = rk["item"].value_counts()
        if n_items:
            summary[f"coverage@{k}"] = len(counts) / n_items
            full = np.zeros(n_items)
            full[: len(counts)] = counts.values
            summary[f"gini@{k}"] = _gini(full)
        if item_pop is not None:
            summary[f"avg_pop@{k}"] = float(rk["item"].map(item_pop).fillna(0).mean())
        if tail_items is not None:
            summary[f"tail_pct@{k}"] = float(rk["item"].isin(tail_items).mean())
            # recall trên các cặp kiểm tra có item thuộc đuôi dài
            t_tail = truth[truth["item"].isin(tail_items)]
            if len(t_tail):
                hit_pairs = t_tail.merge(rk[["user", "item"]], on=["user", "item"], how="inner")
                summary[f"tail_recall@{k}"] = len(hit_pairs) / len(t_tail)
    return summary, per_user


def popularity_info(train: pd.DataFrame, head_ratio: float = 0.2) -> tuple[pd.Series, set]:
    """Độ phổ biến item trong train; đuôi dài = các item NGOÀI top head_ratio item phổ biến nhất."""
    pop = train["item"].value_counts()
    n_head = max(1, int(round(head_ratio * len(pop))))
    tail = set(pop.index[n_head:])
    return pop, tail


def topk_from_scores(scores: np.ndarray, user_ids: list, item_ids: np.ndarray, k: int) -> pd.DataFrame:
    """scores: (n_users, n_items) đã gán -inf cho item cần che. Trả về DataFrame [user, rank, item, score]."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    idx = np.take_along_axis(part, order, axis=1)
    sc = np.take_along_axis(part_scores, order, axis=1)
    n = len(user_ids)
    return pd.DataFrame({
        "user": np.repeat(np.asarray(user_ids, dtype=object), k),
        "rank": np.tile(np.arange(1, k + 1), n),
        "item": item_ids[idx.ravel()],
        "score": sc.ravel(),
    })

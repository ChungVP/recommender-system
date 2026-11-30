"""Module giải thích gợi ý (mục 1.3.2.5): tìm đường đi ≤ 3 bước trên KG nối item đã thích -> item được gợi ý.

Thuật toán (không liệt kê mọi đường đi để tránh bùng nổ ở các nút "hub" như thương hiệu lớn):
  1 bước : rec – h                    (vd also_bought)
  2 bước : rec – e – h                với e ∈ N(rec) ∩ N(h)         (cùng thương hiệu/nền tảng/danh mục/tầm giá)
  3 bước : rec – a – b – h            với a ∈ N(rec), b ∈ N(h), (a,b) là cạnh  (vd danh mục con -> danh mục cha)
Xếp hạng: đường ngắn trước; cùng độ dài thì ưu tiên quan hệ có điểm quan trọng π_u(r) = u·r cao (công thức 1.7),
lấy từ embedding KGCN đã huấn luyện (softmax trên các quan hệ).

Đây là giải thích HẬU NGHIỆM, gần đúng: minh họa mối liên hệ hợp lý, không phải toàn bộ cách mô hình tính điểm.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

TEMPLATES = {  # câu giải thích cho đường 2 bước qua 1 thực thể chung
    "produced_by": "cùng thương hiệu {e}",
    "on_platform": "cùng nền tảng {e}",
    "belongs_to": "cùng danh mục {e}",
    "price_range": "cùng tầm giá {e}",
    "also_bought": "thường được mua cùng",
    "also_viewed": "thường được xem cùng",
}


def entity_label(e: str, titles: dict | None = None) -> str:
    kind, _, name = e.partition("::")
    if kind == "item":
        return (titles or {}).get(name, name)
    return name


class KGExplainer:
    def __init__(self, triples: pd.DataFrame, rel_weight: dict | None = None,
                 user_rel_weight: dict | None = None):
        """triples: [head, relation, tail]; rel_weight: trọng số chung; user_rel_weight: {user: {rel: w}}."""
        self.adj: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        for h, r, t in triples[["head", "relation", "tail"]].itertuples(index=False):
            self.adj[h][t].add(r)
            self.adj[t][h].add(r)
        self.rel_weight = rel_weight or {}
        self.user_rel_weight = user_rel_weight or {}

    @classmethod
    def from_kgcn_embeddings(cls, triples: pd.DataFrame, npz_path: str, users: list | None = None):
        """π_u(r) = softmax_r(u·r) từ embedding KGCN lưu ở s3 (chỉ tính cho users cần thiết)."""
        z = np.load(npz_path, allow_pickle=True)
        rel_tokens = list(z["relation_tokens"])
        keep = [i for i, r in enumerate(rel_tokens) if not str(r).startswith("[")]   # bỏ [PAD], [UI-Relation]
        R = z["relation_emb"][keep]
        rels = [rel_tokens[i] for i in keep]
        u_index = {u: i for i, u in enumerate(z["user_tokens"])}
        uw = {}
        for u in (users if users is not None else list(u_index)):
            if u in u_index:
                s = R @ z["user_emb"][u_index[u]]
                p = np.exp(s - s.max())
                uw[u] = dict(zip(rels, p / p.sum()))
        return cls(triples, user_rel_weight=uw)

    def _w(self, user, rel: str) -> float:
        if user in self.user_rel_weight:
            return float(self.user_rel_weight[user].get(rel, 0.0))
        return float(self.rel_weight.get(rel, 1.0))

    def _score(self, user, rels: list[str]) -> float:
        return float(np.mean([self._w(user, r) for r in rels]))

    def find_paths(self, user, history_items: list[str], rec_item: str, max_hops: int = 3,
                   top_n: int = 3, max_paths: int = 200) -> list[dict]:
        """Trả về tối đa top_n đường đi. Mỗi đường: nodes [rec, ..., h], rels, hops, score."""
        target = "item::" + rec_item
        hist = {"item::" + h for h in history_items if ("item::" + h) != target}
        n_rec = self.adj.get(target, {})
        if not n_rec or not hist:
            return []
        paths = []

        for h in hist & n_rec.keys():                                          # 1 bước
            for r in n_rec[h]:
                paths.append(([target, h], [r]))
        if max_hops >= 2:                                                       # 2 bước
            for h in hist:
                n_h = self.adj.get(h, {})
                small, big = (n_h, n_rec) if len(n_h) < len(n_rec) else (n_rec, n_h)
                for e in small.keys() & big.keys():
                    if e in hist or e == target:
                        continue
                    for r1 in n_rec[e]:
                        for r2 in n_h[e]:
                            paths.append(([target, e, h], [r1, r2]))
                if len(paths) >= max_paths:
                    break
        if max_hops >= 3 and len(paths) < top_n:                                # 3 bước
            for h in hist:
                n_h = self.adj.get(h, {})
                for b in n_h:
                    if b == target or b in hist:
                        continue
                    n_b = self.adj.get(b, {})
                    small, big = (n_rec, n_b) if len(n_rec) < len(n_b) else (n_b, n_rec)
                    for a in small.keys() & big.keys():
                        if a in (h, target) or a in hist:
                            continue
                        paths.append(([target, a, b, h], [next(iter(n_rec[a])), next(iter(n_b[a])),
                                                          next(iter(n_h[b]))]))
                        if len(paths) >= max_paths:
                            break
                    if len(paths) >= max_paths:
                        break
                if len(paths) >= max_paths:
                    break

        out = [{"nodes": n, "rels": r, "hops": len(r), "score": self._score(user, r)} for n, r in paths]
        out.sort(key=lambda p: (p["hops"], -p["score"]))
        seen, uniq = set(), []
        for p in out:
            key = tuple(p["nodes"])
            if key not in seen:
                seen.add(key)
                uniq.append(p)
            if len(uniq) >= top_n:
                break
        return uniq

    @staticmethod
    def to_text(path: dict, titles: dict | None = None) -> str:
        nodes, rels = path["nodes"], path["rels"]
        liked = entity_label(nodes[-1], titles)
        if path["hops"] == 2 and rels[0] == rels[1] and rels[0] in TEMPLATES:
            return f"Vì bạn đã thích «{liked}» — {TEMPLATES[rels[0]].format(e=entity_label(nodes[1], titles))}"
        if path["hops"] == 1 and rels[0] in TEMPLATES:
            return f"Vì bạn đã thích «{liked}» — {TEMPLATES[rels[0]]}"
        parts = [f"«{entity_label(nodes[-1], titles)}»"]
        for i in range(len(rels) - 1, -1, -1):
            parts.append(f"—[{rels[i]}]— {entity_label(nodes[i], titles)}")
        return "Vì bạn đã thích " + " ".join(parts)


def explanation_coverage(explainer: KGExplainer, topk: pd.DataFrame, history: dict, k: int = 10,
                         max_users: int | None = 2000, seed: int = 0) -> dict:
    """% gợi ý trong top-k có đường giải thích ≤ 1/2/3 bước + phân bố quan hệ trên đường tốt nhất."""
    tk = topk[topk["rank"] <= k]
    users = tk["user"].unique()
    if max_users and len(users) > max_users:
        users = np.random.default_rng(seed).choice(users, max_users, replace=False)
    tk = tk[tk["user"].isin(set(users))]
    hops, rel_counter, n = Counter(), Counter(), 0
    for u, it in tk[["user", "item"]].itertuples(index=False):
        n += 1
        best = explainer.find_paths(u, history.get(u, []), it, top_n=1)
        if best:
            hops[best[0]["hops"]] += 1
            rel_counter.update(best[0]["rels"])
        else:
            hops[0] += 1
    res = {"n_recs": n, "k": k}
    for h in (1, 2, 3):
        res[f"cov_le_{h}hop"] = sum(hops[x] for x in range(1, h + 1)) / n if n else 0.0
    res["no_path"] = hops[0] / n if n else 0.0
    found = sum(hops[x] for x in (1, 2, 3))
    res["avg_hops"] = sum(x * hops[x] for x in (1, 2, 3)) / found if found else None
    res["relations_on_best_path"] = dict(rel_counter.most_common())
    return res

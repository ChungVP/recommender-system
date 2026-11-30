"""Sinh dữ liệu GIẢ cùng định dạng thô với Amazon 2018 để smoke-test toàn bộ pipeline trong vài phút.

Mô phỏng cả các lỗi bẩn thật đã quan sát: brand có tiền tố 'by\\n    \\n    ', viết hoa lẫn lộn,
category lẫn '</span></span></span>' + câu mô tả, '&amp;', 'Retro Gaming & Microconsoles' ở cấp 1,
price là HTML, asin trùng lặp trong metadata, đánh giá trùng (user,item).
Dữ liệu có cấu trúc ẩn: mỗi user thích vài thương hiệu/nền tảng -> KG thực sự có ích.

    python make_synthetic.py --out ../work_synth/raw
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

PLATFORMS = ["PC", "PlayStation 4", "Xbox One", "Nintendo Switch", "Wii", "Nintendo DS"]
RETRO = ["PlayStation", "Nintendo 64", "Sega Genesis"]
TYPES = ["Games", "Accessories", "Controllers", "Digital Games"]
GENRES = ["RPG", "Shooter", "Sports", "Racing", "Puzzle"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--users", type=int, default=4000)
    p.add_argument("--items", type=int, default=1500)
    p.add_argument("--brands", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    brands = [f"Studio{b:02d}" for b in range(a.brands)]
    items = [f"B{10_000_000 + i:08d}" for i in range(a.items)]
    item_brand = rng.integers(0, a.brands, a.items)
    all_plat = PLATFORMS + RETRO
    item_plat = rng.integers(0, len(all_plat), a.items)
    item_genre = rng.integers(0, len(GENRES), a.items)
    item_quality = rng.normal(0, 1, a.items)
    popularity = np.exp(rng.normal(0, 1.2, a.items))

    rows = []
    t_base = 1_300_000_000
    for u in range(a.users):
        fav_b = rng.choice(a.brands, 3, replace=False)
        fav_p = rng.choice(len(all_plat), 2, replace=False)
        fav_g = rng.integers(0, len(GENRES))
        aff = (2.0 * np.isin(item_brand, fav_b) + 1.5 * np.isin(item_plat, fav_p)
               + 0.8 * (item_genre == fav_g) + 0.3 * item_quality)
        prob = popularity * np.exp(aff)
        prob /= prob.sum()
        n = int(np.clip(rng.lognormal(2.2, 0.7), 3, 120))
        chosen = rng.choice(a.items, size=min(n, a.items), replace=False, p=prob)
        ts = np.sort(t_base + rng.integers(0, 200_000_000, len(chosen)) // 86400 * 86400)
        for it, t in zip(chosen, ts):
            r = float(np.clip(round(3.6 + 0.6 * aff[it] / 2 + rng.normal(0, 1)), 1, 5))
            rows.append((items[it], f"A{u:07d}XYZ", r, int(t)))
            if rng.random() < 0.02:                                      # đánh giá trùng
                rows.append((items[it], f"A{u:07d}XYZ", 5.0, int(t + 86400 * 30)))
    rng.shuffle(rows)
    with open(a.out / "Video_Games.csv", "w", encoding="utf-8") as f:
        for it, us, r, t in rows:
            f.write(f"{it},{us},{r},{t}\n")

    html_price = '\n\t\t\t\t<span class="verticalAlign a-size-large"'
    with gzip.open(a.out / "meta_Video_Games.json.gz", "wt", encoding="utf-8") as f:
        for i, asin in enumerate(items):
            b = brands[item_brand[i]]
            style = rng.random()
            brand = (f"by\n    \n    {b}" if style < 0.4 else b.upper() if style < 0.5
                     else f" {b.lower()} " if style < 0.6 else "" if style < 0.66 else b)
            plat = all_plat[item_plat[i]]
            cat = ["Video Games"]
            cat += ["Retro Gaming &amp; Microconsoles", plat] if plat in RETRO else [plat]
            cat += [TYPES[0] if rng.random() < 0.8 else TYPES[rng.integers(1, 4)], GENRES[item_genre[i]]]
            if rng.random() < 0.15:
                cat += ["</span></span></span>", "Includes an exclusive bonus map and a very long description " * 2]
            if rng.random() < 0.05:
                cat = []
            price = (f"${np.round(np.exp(rng.normal(3, 0.8)), 2)}" if rng.random() < 0.65 else
                     html_price if rng.random() < 0.6 else "")
            same_b = [items[j] for j in np.flatnonzero(item_brand == item_brand[i])[:8] if j != i]
            others = [f"B9{rng.integers(0, 10**7):07d}" for _ in range(3)]     # item ngoài tập dữ liệu
            rec = {"asin": asin, "title": f"{GENRES[item_genre[i]]} Game {i} &amp; Friends ({plat})",
                   "brand": brand, "category": cat, "main_cat": "Video Games", "price": price,
                   "also_buy": list(rng.permutation(same_b)[:4]) + others[:1] if rng.random() < 0.5 else [],
                   "also_view": list(rng.permutation(same_b)[:6]) + others if rng.random() < 0.6 else [],
                   "feature": [], "description": [], "rank": "", "tech1": "", "similar_item": ""}
            f.write(json.dumps(rec) + "\n")
            if rng.random() < 0.03:                                          # asin trùng
                f.write(json.dumps(rec) + "\n")
    print(f"Đã sinh {len(rows):,} đánh giá, {a.items} item vào {a.out}")


if __name__ == "__main__":
    main()

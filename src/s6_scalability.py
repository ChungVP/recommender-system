"""Bước 6: đo khả năng mở rộng của pipeline tiền xử lý (mục 1.5.6).

Hai thí nghiệm, đều chạy đúng mã s1_preprocess.py ở chế độ --bench-out (mỗi cấu hình là 1 tiến trình
riêng để đổi được số lõi local[n]):
  A. Strong scaling : dữ liệu cố định (100%), số lõi 1, 2, 4, 8, 16 -> thời gian & speedup
  B. Data scaling   : 10%, 25%, 50%, 100% và nhân bản x2, x4, x8 (giả lập dữ liệu lớn hơn)
                      Spark local[*] so với pandas một luồng làm CÙNG các bước
Tùy chọn --ratings trỏ tới Electronics.csv (~21 triệu dòng) để có dữ liệu thật lớn hơn.

LƯU Ý khi viết báo cáo: đây là Spark chế độ local trên 1 máy (song song đa lõi), không phải cụm nhiều
máy. Kết quả cho thấy xu hướng mở rộng, còn con số tuyệt đối sẽ khác khi chạy trên cụm thật.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import FIG_DIR, RATINGS_FILE, RAW_DIR, TABLE_DIR, WORK, ensure_dirs, log, read_json

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratings", type=Path, default=RAW_DIR / RATINGS_FILE)
    p.add_argument("--cores", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--scale-ups", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--pandas-max-scale", type=int, default=4, help="pandas chỉ chạy tới mức nhân bản này")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--kcore", type=int, default=5)
    p.add_argument("--driver-memory", default="12g")
    return p.parse_args()


def run_spark(args, master: str, frac: float, scale: int) -> dict:
    out = WORK / "bench" / f"spark_{master.replace('[', '').replace(']', '').replace('*', 'all')}_{frac}_{scale}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "s1_preprocess.py"), "--ratings", str(args.ratings), "--master", master,
           "--sample-frac", str(frac), "--scale-up", str(scale), "--kcore", str(args.kcore),
           "--driver-memory", args.driver_memory, "--bench-out", str(out)]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=HERE)
    wall = time.perf_counter() - t0
    r = read_json(out)
    return {"engine": "spark", "master": master, "frac": frac, "scale_up": scale,
            "rows_input": r["rows_clean"], "rows_final": r["rows_final"],
            "time_s": r["times"]["total"], "wall_incl_jvm_s": round(wall, 2),
            **{f"t_{k}": v for k, v in r["times"].items() if k != "total"}}


def run_pandas(args, frac: float, scale: int) -> dict:
    """Cùng các bước như s1 nhưng bằng pandas trên 1 luồng."""
    t0 = time.perf_counter()
    try:
        df = pd.read_csv(args.ratings, names=["item", "user", "rating", "ts"], header=None,
                         dtype={"item": str, "user": str, "rating": float, "ts": "Int64"})
        if frac < 1:
            df = df.sample(frac=frac, random_state=42)
        if scale > 1:
            df = pd.concat([df] + [df.assign(user=df["user"] + f"_r{i}") for i in range(1, scale)],
                           ignore_index=True)
        df = df.dropna()
        df = df[df["rating"].between(1, 5)]
        n_in = len(df)
        df = df.sort_values("ts").drop_duplicates(["user", "item"], keep="first")
        df = df[df["rating"] >= 4][["user", "item", "ts"]]
        n = -1
        while n != len(df):
            n = len(df)
            df = df[df.groupby("user")["item"].transform("size") >= args.kcore]
            df = df[df.groupby("item")["user"].transform("size") >= args.kcore]
        df = df.sort_values(["user", "ts", "item"], ascending=[True, False, False])
        rn = df.groupby("user").cumcount()
        df["split"] = np.select([rn == 0, rn == 1], ["test", "valid"], "train")
        train_items = set(df.loc[df["split"] == "train", "item"])            # giống s1: bỏ cặp eval có item lạnh
        df = df[(df["split"] == "train") | df["item"].isin(train_items)]
        return {"engine": "pandas", "master": "1 luồng", "frac": frac, "scale_up": scale, "rows_input": n_in,
                "rows_final": len(df), "time_s": round(time.perf_counter() - t0, 2)}
    except MemoryError:
        return {"engine": "pandas", "master": "1 luồng", "frac": frac, "scale_up": scale,
                "rows_input": None, "rows_final": None, "time_s": None, "note": "MemoryError"}


def plots(df: pd.DataFrame):
    from plotstyle import SERIES, TEXT2, save, setup
    import matplotlib.pyplot as plt
    setup()
    a = df[(df.exp == "A")].groupby("cores")["time_s"].median().sort_index()
    if len(a) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        axes[0].plot(a.index, a.values, marker="o", color=SERIES[0])
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(a.index, [str(c) for c in a.index])
        axes[0].set_xlabel("Số lõi CPU (local[n])")
        axes[0].set_ylabel("Thời gian tiền xử lý (s)")
        axes[0].set_title("Thời gian theo số lõi", loc="left")
        sp = a.iloc[0] / a
        axes[1].plot(sp.index, sp.values, marker="o", color=SERIES[0], label="Thực tế")
        axes[1].plot(sp.index, sp.index / sp.index[0], linestyle="--", color=TEXT2, linewidth=1.2,
                     label="Lý tưởng (tuyến tính)")
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(sp.index, [str(c) for c in sp.index])
        axes[1].set_xlabel("Số lõi CPU (local[n])")
        axes[1].set_ylabel("Speedup")
        axes[1].set_title("Speedup so với 1 lõi", loc="left")
        axes[1].legend()
        save(fig, FIG_DIR / "fig_scal_cores.png")
    b = df[df.exp == "B"].dropna(subset=["time_s"])
    if len(b):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for i, (eng, lab) in enumerate((("spark", "Spark local[*]"), ("pandas", "pandas (1 luồng)"))):
            d = b[b.engine == eng].groupby("rows_input")["time_s"].median().sort_index()
            if len(d):
                ax.plot(d.index / 1e6, d.values, marker="o", color=SERIES[i], label=lab)
        ax.set_xlabel("Số dòng đầu vào (triệu)")
        ax.set_ylabel("Thời gian tiền xử lý (s)")
        ax.set_title("Thời gian theo kích thước dữ liệu", loc="left")
        ax.legend()
        save(fig, FIG_DIR / "fig_scal_size.png")


def main():
    args = parse_args()
    ensure_dirs()
    rows = []
    for rep in range(args.repeats):
        for c in args.cores:
            log(f"[A] lặp {rep}: local[{c}], 100% dữ liệu")
            rows.append({"exp": "A", "cores": c, "rep": rep, **run_spark(args, f"local[{c}]", 1.0, 1)})
        for f in args.fractions:
            rows.append({"exp": "B", "rep": rep, **run_spark(args, "local[*]", f, 1)})
            rows.append({"exp": "B", "rep": rep, **run_pandas(args, f, 1)})
        for s in args.scale_ups:
            rows.append({"exp": "B", "rep": rep, **run_spark(args, "local[*]", 1.0, s)})
            if s <= args.pandas_max_scale:
                rows.append({"exp": "B", "rep": rep, **run_pandas(args, 1.0, s)})
        pd.DataFrame(rows).to_csv(TABLE_DIR / "scalability_raw.csv", index=False)

    df = pd.DataFrame(rows)
    summ = (df.groupby(["exp", "engine", "master", "frac", "scale_up"], dropna=False)
            .agg(rows_input=("rows_input", "first"), rows_final=("rows_final", "first"),
                 time_s_median=("time_s", "median"), time_s_min=("time_s", "min"), runs=("time_s", "size"))
            .reset_index().sort_values(["exp", "engine", "rows_input", "master"]))
    summ.to_csv(TABLE_DIR / "scalability.csv", index=False)
    try:
        (TABLE_DIR / "scalability.md").write_text(summ.to_markdown(index=False, floatfmt=".2f"), encoding="utf-8")
    except ImportError:
        (TABLE_DIR / "scalability.md").write_text(summ.to_string(index=False), encoding="utf-8")
    plots(df)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

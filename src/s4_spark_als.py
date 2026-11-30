"""Bước 4: baseline Big Data — ALS phản hồi ngầm (Hu et al. 2008) trên Spark MLlib.

- Huấn luyện PHÂN TÁN bằng pyspark.ml.recommendation.ALS(implicitPrefs=True)  (công thức 1.3)
- Dò siêu tham số (rank, regParam, alpha) trên tập valid theo NDCG@10 (che item train)
- Đánh giá test bằng evaluator CHUNG, che item train+valid — y hệt giao thức RecBole full-sort
- Ghi kết quả cùng định dạng với s3 (runs.jsonl + topk parquet) để s5 so sánh trực tiếp
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from common import (PROC_DIR, RESULTS_FILE, TABLE_DIR, TOPK_DIR, WORK, append_jsonl, ensure_dirs, log)
from evaluator import evaluate_topk, topk_from_scores
from spark_session import get_spark


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", nargs="+", type=int, default=[32, 64])
    p.add_argument("--regs", nargs="+", type=float, default=[0.01, 0.1])
    p.add_argument("--alphas", nargs="+", type=float, default=[1.0, 10.0, 40.0])
    p.add_argument("--max-iter", type=int, default=15)
    p.add_argument("--seeds", nargs="+", type=int, default=[2020, 2021, 2022])
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--master", default=None)
    p.add_argument("--tag", default="main")
    return p.parse_args()


def factors_to_dense(df, n: int, rank: int) -> np.ndarray:
    pdf = df.toPandas()
    M = np.zeros((n, rank), dtype=np.float32)
    if len(pdf):
        M[pdf["id"].to_numpy()] = np.stack(pdf["features"].to_numpy()).astype(np.float32)
    return M


def recommend(U, V, users: np.ndarray, history: dict, k: int, chunk: int = 2048):
    frames = []
    item_ids = np.arange(V.shape[0])
    for s in range(0, len(users), chunk):
        ub = users[s:s + chunk]
        scores = U[ub] @ V.T
        for row, u in enumerate(ub):
            h = history.get(u)
            if h is not None:
                scores[row, h] = -np.inf
        frames.append(topk_from_scores(scores, list(ub), item_ids, k))
    return pd.concat(frames, ignore_index=True)


def main():
    args = parse_args()
    ensure_dirs()
    spark = get_spark("s4_spark_als", master=args.master)
    spark.sparkContext.setCheckpointDir(str(WORK / "spark_ckpt"))
    from pyspark.ml.feature import StringIndexer
    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F

    inter = spark.read.parquet(str(PROC_DIR / "interactions.parquet"))
    uidx = StringIndexer(inputCol="user", outputCol="uid_d").fit(inter)
    iidx = StringIndexer(inputCol="item", outputCol="iid_d").fit(inter.filter(F.col("split") == "train"))
    data = (iidx.transform(uidx.transform(inter))
            .withColumn("uid", F.col("uid_d").cast("int")).withColumn("iid", F.col("iid_d").cast("int")))
    train = data.filter(F.col("split") == "train").select("uid", "iid", F.lit(1.0).alias("r")).cache()
    n_train = train.count()
    user_labels = np.array(uidx.labels, dtype=object)
    item_labels = np.array(iidx.labels, dtype=object)
    n_users, n_items = len(user_labels), len(item_labels)
    log(f"ALS: {n_users:,} user, {n_items:,} item, {n_train:,} tương tác train")

    pdf = data.select("uid", "iid", "split").toPandas()
    hist_train = {u: g.to_numpy() for u, g in pdf[pdf.split == "train"].groupby("uid")["iid"]}
    hist_tv = {u: g.to_numpy() for u, g in pdf[pdf.split != "test"].groupby("uid")["iid"]}
    valid_truth = pdf[pdf.split == "valid"][["uid", "iid"]].rename(columns={"uid": "user", "iid": "item"})
    test_truth = pdf[pdf.split == "test"][["uid", "iid"]].rename(columns={"uid": "user", "iid": "item"})

    def fit(rank, reg, alpha, seed):
        als = ALS(rank=rank, regParam=reg, alpha=alpha, maxIter=args.max_iter, implicitPrefs=True,
                  userCol="uid", itemCol="iid", ratingCol="r", seed=seed, checkpointInterval=5,
                  coldStartStrategy="drop")
        t0 = time.perf_counter()
        model = als.fit(train)
        U = factors_to_dense(model.userFactors, n_users, rank)   # toPandas kích hoạt tính toán
        V = factors_to_dense(model.itemFactors, n_items, rank)
        return U, V, time.perf_counter() - t0

    # --- dò siêu tham số trên valid
    tuning = []
    for rank, reg, alpha in itertools.product(args.ranks, args.regs, args.alphas):
        U, V, t = fit(rank, reg, alpha, args.seeds[0])
        rec = recommend(U, V, valid_truth["user"].unique(), hist_train, 10)
        s, _ = evaluate_topk(rec, valid_truth, ks=[10])
        tuning.append({"rank": rank, "regParam": reg, "alpha": alpha, "valid_ndcg@10": s["ndcg@10"],
                       "valid_hit@10": s["hit@10"], "fit_time_s": round(t, 2)})
        log(f"  rank={rank} reg={reg} alpha={alpha}: NDCG@10={s['ndcg@10']:.5f} ({t:.1f}s)")
    tdf = pd.DataFrame(tuning).sort_values("valid_ndcg@10", ascending=False)
    tdf.to_csv(TABLE_DIR / "als_tuning.csv", index=False)
    best = tdf.iloc[0]
    params = {"rank": int(best["rank"]), "regParam": float(best["regParam"]), "alpha": float(best["alpha"]),
              "maxIter": args.max_iter}
    log(f"Cấu hình ALS tốt nhất: {params}")

    # --- đánh giá test với nhiều seed
    test_users = test_truth["user"].unique()
    for seed in args.seeds:
        U, V, t = fit(params["rank"], params["regParam"], params["alpha"], seed)
        t0 = time.perf_counter()
        rec = recommend(U, V, test_users, hist_tv, args.topk)
        infer = time.perf_counter() - t0
        s, _ = evaluate_topk(rec, test_truth, ks=[10, 20])
        rec["user"] = user_labels[rec["user"].astype(int).to_numpy()]
        rec["item"] = item_labels[rec["item"].astype(int).to_numpy()]
        run_id = f"ALS__vg__{args.tag}__best__s{seed}"
        path = TOPK_DIR / f"{run_id}.parquet"
        rec.to_parquet(path, index=False)
        append_jsonl({"run_id": run_id, "model": "ALS", "dataset": "vg", "tag": args.tag, "seed": seed,
                      "params": params, "test_own": s, "train_time_s": round(t, 2),
                      "test_eval_time_s": round(infer, 2), "n_params": int(U.size + V.size),
                      "device": f"spark {spark.sparkContext.master}", "n_users": n_users, "n_items": n_items,
                      "topk_file": str(path)}, RESULTS_FILE)
        log(f"  seed={seed}: test NDCG@10={s['ndcg@10']:.5f} Hit@10={s['hit@10']:.5f} (train {t:.1f}s)")
    spark.stop()


if __name__ == "__main__":
    main()

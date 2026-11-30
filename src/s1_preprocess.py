"""Bước 1: tiền xử lý dữ liệu tương tác bằng Apache Spark.

Đầu vào : Video_Games.csv (ratings-only, 2.565.349 dòng, không header: item,user,rating,timestamp)
Đầu ra  : processed/interactions.parquet (user,item,ts,rating,split)
          dataset/vg/vg.{train,valid,test}.inter  (định dạng RecBole)
          outputs/tables/s1_stats.json, deg_user.csv, deg_item.csv, rating_dist.csv

Các bước (đều là phép biến đổi Spark DataFrame, thực thi phân tán theo partition):
  1. Đọc CSV với schema tường minh, bỏ dòng lỗi/điểm ngoài [1,5]
  2. Loại trùng (user,item): giữ lần đánh giá SỚM NHẤT (min_by)
  3. Phản hồi ngầm: giữ rating >= 4   (công thức 1.6)
  4. Lọc k-core LẶP tới hội tụ (mỗi vòng: 2 groupBy + 2 left-semi join; localCheckpoint cắt lineage)
  5. Chia leave-one-out theo thời gian: tương tác cuối -> test, áp chót -> valid, còn lại -> train
  6. Bỏ cặp valid/test có item không xuất hiện trong train (item lạnh hoàn toàn)

Chế độ benchmark (--bench-out) dùng cho s6_scalability: chỉ đo thời gian, không ghi kết quả.
"""
from __future__ import annotations

import argparse
from functools import reduce
from pathlib import Path

from common import (DATASET_DIR, DATASET_NAME, PROC_DIR, RATINGS_FILE, RAW_DIR, TABLE_DIR,
                    Timer, ensure_dirs, log, write_json)
from spark_session import get_spark


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratings", type=Path, default=RAW_DIR / RATINGS_FILE)
    p.add_argument("--kcore", type=int, default=5)
    p.add_argument("--min-rating", type=float, default=4.0)
    p.add_argument("--sample-frac", type=float, default=1.0, help="lấy mẫu ngẫu nhiên dòng (thí nghiệm mở rộng)")
    p.add_argument("--scale-up", type=int, default=1,
                   help="nhân bản dữ liệu N lần (user id thêm hậu tố _rI) để giả lập dữ liệu lớn hơn")
    p.add_argument("--master", default=None, help="vd local[4]; mặc định local[*]")
    p.add_argument("--driver-memory", default=None)
    p.add_argument("--bench-out", type=Path, default=None, help="chỉ đo thời gian, ghi JSON vào đây")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_ratings(spark, path: Path, sample_frac: float, scale_up: int, seed: int):
    from pyspark.sql import DataFrame, functions as F, types as T

    schema = T.StructType([
        T.StructField("item", T.StringType()),
        T.StructField("user", T.StringType()),
        T.StructField("rating", T.DoubleType()),
        T.StructField("ts", T.LongType()),
    ])
    df = spark.read.csv(str(path), schema=schema, header=False, mode="DROPMALFORMED")
    if sample_frac < 1.0:
        df = df.sample(fraction=sample_frac, seed=seed)
    if scale_up > 1:
        copies = [df] + [df.withColumn("user", F.concat(F.col("user"), F.lit(f"_r{i}")))
                         for i in range(1, scale_up)]
        df = reduce(DataFrame.unionByName, copies)
    return df


def iterative_kcore(df, k: int, max_iter: int = 50):
    """Lọc k-core lặp: loại user/item < k tương tác cho tới khi số dòng không đổi."""
    from pyspark.sql import functions as F

    cur = df.localCheckpoint(eager=True)
    n = cur.count()
    history = [{"iter": 0, "rows": n}]
    for it in range(1, max_iter + 1):
        users_ok = cur.groupBy("user").count().filter(F.col("count") >= k).select("user")
        nxt = cur.join(users_ok, "user", "left_semi")
        items_ok = nxt.groupBy("item").count().filter(F.col("count") >= k).select("item")
        nxt = nxt.join(items_ok, "item", "left_semi").localCheckpoint(eager=True)
        n_new = nxt.count()
        history.append({"iter": it, "rows": n_new})
        log(f"k-core vòng {it}: {n:,} -> {n_new:,} dòng")
        cur = nxt
        if n_new == n:
            break
        n = n_new
    return cur, history


def leave_one_out_split(df):
    """Theo từng user, sắp theo thời gian giảm dần (hòa thời gian -> theo item để tất định)."""
    from pyspark.sql import Window, functions as F

    w = Window.partitionBy("user").orderBy(F.col("ts").desc(), F.col("item").desc())
    df = df.withColumn("_rn", F.row_number().over(w))
    df = df.withColumn("split", F.when(F.col("_rn") == 1, "test")
                       .when(F.col("_rn") == 2, "valid").otherwise("train")).drop("_rn")
    train_items = df.filter(F.col("split") == "train").select("item").distinct()
    cold = df.filter(F.col("split") != "train").join(train_items, "item", "left_anti")
    n_cold = cold.count()
    df = df.join(cold.select("user", "item"), ["user", "item"], "left_anti")
    return df, n_cold


def summarize(df, name: str) -> dict:
    from pyspark.sql import functions as F

    row = df.agg(F.count("*").alias("n"), F.countDistinct("user").alias("u"),
                 F.countDistinct("item").alias("i")).collect()[0]
    n, u, i = row["n"], row["u"], row["i"]
    return {"step": name, "interactions": n, "users": u, "items": i,
            "sparsity": round(1 - n / (u * i), 6) if u and i else None,
            "avg_per_user": round(n / u, 2) if u else None,
            "avg_per_item": round(n / i, 2) if i else None}


def write_recbole_inter(df) -> dict:
    """Xuất tệp nguyên tử RecBole. Sau lọc dữ liệu chỉ còn vài trăm nghìn dòng nên toPandas an toàn."""
    out = DATASET_DIR / DATASET_NAME
    out.mkdir(parents=True, exist_ok=True)
    pdf = df.select("user", "item", "ts", "split").toPandas()
    pdf = pdf.sort_values(["user", "ts", "item"])
    counts = {}
    for split in ("train", "valid", "test"):
        part = pdf[pdf["split"] == split][["user", "item", "ts"]]
        part.columns = ["user_id:token", "item_id:token", "timestamp:float"]
        part.to_csv(out / f"{DATASET_NAME}.{split}.inter", sep="\t", index=False)
        counts[split] = len(part)
    log(f"Đã ghi tệp RecBole vào {out}: {counts}")
    return counts


def main():
    args = parse_args()
    ensure_dirs()
    timer = Timer()
    spark = get_spark("s1_preprocess", master=args.master, driver_memory=args.driver_memory)
    from pyspark.sql import functions as F

    bench = args.bench_out is not None
    steps = []
    with timer("total"):
        with timer("read_clean"):
            raw = load_ratings(spark, args.ratings, args.sample_frac, args.scale_up, args.seed)
            clean = raw.dropna().filter(F.col("rating").between(1, 5)).cache()
            n_clean = clean.count()
        log(f"Đọc xong: {n_clean:,} dòng hợp lệ")
        if not bench:
            steps.append(summarize(clean, "raw_clean"))
            rating_dist = clean.groupBy("rating").count().orderBy("rating").toPandas()

        with timer("dedupe"):
            dedup = (clean.groupBy("user", "item")
                     .agg(F.min("ts").alias("ts"), F.min_by("rating", "ts").alias("rating"))
                     .cache())
            n_dedup = dedup.count()
        clean.unpersist()
        log(f"Sau loại trùng: {n_dedup:,}")
        if not bench:
            steps.append(summarize(dedup, "dedupe"))

        with timer("implicit"):
            pos = dedup.filter(F.col("rating") >= args.min_rating)
            n_pos = pos.count()
        log(f"Tương tác dương (rating >= {args.min_rating}): {n_pos:,}")
        if not bench:
            steps.append(summarize(pos, "implicit_pos"))

        with timer("kcore"):
            core, kcore_hist = iterative_kcore(pos, args.kcore)
        if not bench:
            steps.append(summarize(core, f"{args.kcore}-core"))

        with timer("split"):
            final, n_cold = leave_one_out_split(core)
            final = final.cache()
            split_counts = {r["split"]: r["count"] for r in final.groupBy("split").count().collect()}
        log(f"Chia LOO: {split_counts}; bỏ {n_cold} cặp valid/test có item không có trong train")

        if not bench:
            with timer("write"):
                final.write.mode("overwrite").parquet(str(PROC_DIR / "interactions.parquet"))
                recbole_counts = write_recbole_inter(final)

    if bench:
        write_json({"rows_clean": n_clean, "rows_final": sum(split_counts.values()),
                    "kcore_iters": len(kcore_hist) - 1, "times": timer.records,
                    "master": args.master, "sample_frac": args.sample_frac,
                    "scale_up": args.scale_up}, args.bench_out)
        spark.stop()
        return

    steps.append(summarize(final, "final_after_split"))
    train = final.filter(F.col("split") == "train")
    deg_user = (train.groupBy("user").count().groupBy("count").agg(F.count("*").alias("n_users"))
                .orderBy("count").toPandas().rename(columns={"count": "train_interactions"}))
    deg_item = (train.groupBy("item").count().groupBy("count").agg(F.count("*").alias("n_items"))
                .orderBy("count").toPandas().rename(columns={"count": "train_interactions"}))
    deg_user.to_csv(TABLE_DIR / "deg_user.csv", index=False)
    deg_item.to_csv(TABLE_DIR / "deg_item.csv", index=False)
    rating_dist.to_csv(TABLE_DIR / "rating_dist.csv", index=False)

    stats = {"args": {k: str(v) for k, v in vars(args).items()}, "steps": steps,
             "kcore_history": kcore_hist, "split_counts": split_counts,
             "dropped_cold_eval_pairs": n_cold, "recbole_files": recbole_counts,
             "times_sec": timer.records}
    write_json(stats, TABLE_DIR / "s1_stats.json")
    log("Bảng thống kê từng bước:")
    for s in steps:
        print("   ", s)
    spark.stop()


if __name__ == "__main__":
    main()

"""Bước 2: xây dựng đồ thị tri thức (KG) từ metadata Amazon bằng Spark + xuất các biến thể KG cho RecBole.

Metadata thật rất bẩn (đã kiểm tra trên mẫu):
  - brand có tiền tố "by\\n    \\n    ", đôi khi là tên sản phẩm; viết hoa/thường lẫn lộn
  - category lẫn rác HTML '</span></span></span>' và câu mô tả dài phía sau; có '&amp;'
  - cấp 1 của category thường là NỀN TẢNG (PC, Wii, PlayStation 4...), riêng
    'Retro Gaming & Microconsoles' thì nền tảng nằm ở cấp 2
  - ~1/3 trường price là HTML, không phải số

Quan hệ (Bảng 1.2 mở rộng):
  item -produced_by->   brand::<tên>                 nhóm 'brand'
  item -on_platform->   plat::<nền tảng>             nhóm 'platform'
  item -belongs_to->    cat::<đường dẫn lá>          nhóm 'category'
  cat  -subcategory_of-> cat::<đường dẫn cha>        nhóm 'category'  (tạo cấu trúc nhiều bước)
  item -price_range->   price::q1..q5 (ngũ phân vị)  nhóm 'price'
  item -also_bought-    item                         nhóm 'also_bought' (hành vi -> nguy cơ rò rỉ)
  item -also_viewed-    item                         nhóm 'also_viewed' (hành vi -> nguy cơ rò rỉ)
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from common import (DATASET_DIR, DATASET_NAME, KG_PREFIX, META_FILE, PROC_DIR, RAW_DIR, TABLE_DIR,
                    Timer, ensure_dirs, log, write_json)
from spark_session import get_spark

GROUPS_ATTR = ["brand", "platform", "category", "price"]
GROUPS_BEHAVIOR = ["also_bought", "also_viewed"]
VARIANTS = {
    "full": GROUPS_ATTR + GROUPS_BEHAVIOR,
    "attr": GROUPS_ATTR,
    "attr_no_brand": [g for g in GROUPS_ATTR if g != "brand"],
    "attr_no_platform": [g for g in GROUPS_ATTR if g != "platform"],
    "attr_no_category": [g for g in GROUPS_ATTR if g != "category"],
    "attr_no_price": [g for g in GROUPS_ATTR if g != "price"],
    "attr_ab": GROUPS_ATTR + ["also_bought"],
    "behavior": GROUPS_BEHAVIOR,
}
CONTAINERS = ["retro gaming & microconsoles", "more systems"]      # nền tảng nằm ở cấp kế tiếp
NON_PLATFORM = ["accessories", "digital games", "kids & family", "online game services"]
BAD_BRANDS = ["", "unknown", "na", "n/a", "none", "null", "generic", "various", "unbranded",
              "does not apply", "-"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", type=Path, default=RAW_DIR / META_FILE)
    p.add_argument("--price-bins", type=int, default=5)
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--master", default=None)
    return p.parse_args()


def unescape(c):
    from pyspark.sql import functions as F
    for a, b in [("&amp;", "&"), ("&quot;", '"'), ("&#39;", "'"), ("&nbsp;", " "),
                 ("&lt;", "<"), ("&gt;", ">")]:
        c = F.regexp_replace(c, a, b)
    return c


def norm_text(c):
    """unescape HTML, gộp khoảng trắng, chữ thường, cắt hai đầu."""
    from pyspark.sql import functions as F
    return F.lower(F.trim(F.regexp_replace(unescape(c), r"\s+", " ")))


def load_meta(spark, path: Path):
    from pyspark.sql import types as T
    schema = T.StructType([
        T.StructField("asin", T.StringType()),
        T.StructField("title", T.StringType()),
        T.StructField("brand", T.StringType()),
        T.StructField("category", T.ArrayType(T.StringType())),
        T.StructField("main_cat", T.StringType()),
        T.StructField("price", T.StringType()),
        T.StructField("also_buy", T.ArrayType(T.StringType())),
        T.StructField("also_view", T.ArrayType(T.StringType())),
    ])
    # .json.gz không chia nhỏ được (1 task đọc) -> repartition để các bước sau chạy song song
    return spark.read.schema(schema).json(str(path)).repartition(32)


def clean_items(meta, items):
    """Trả về bảng item sạch: item, title, brand, path(array), platform, price."""
    from pyspark.sql import functions as F

    meta = meta.filter(F.col("asin").isNotNull()).dropDuplicates(["asin"]).withColumnRenamed("asin", "item")
    m = items.join(meta, "item", "left")

    # --- brand
    b = F.regexp_replace(unescape(F.col("brand")), r"^\s*[Bb]y\s+", "")
    b = F.lower(F.trim(F.regexp_replace(b, r"\s+", " ")))
    b = F.regexp_replace(b, r"(,|\s)\s*(inc|ltd|llc|co|corp|corporation)\.?$", "")
    b = F.trim(F.regexp_replace(b, r"[.,;:]+$", ""))
    m = m.withColumn("brand_clean", F.when(
        (~b.isin(BAD_BRANDS)) & (F.length(b).between(2, 50)) & (~b.rlike("[<>]")), b))

    # --- category: cắt tại phần tử rác đầu tiên, bỏ gốc 'Video Games'
    cats = F.transform(F.coalesce(F.col("category"), F.array().cast("array<string>")),
                       lambda x: norm_text(x))
    bad_idx = F.array_position(F.transform(cats, lambda x: x.contains("<") | (F.length(x) > 60)
                                           | (F.length(x) == 0)), True)
    cats = F.when(bad_idx > 0, F.slice(cats, 1, bad_idx - 1)).otherwise(cats)
    m = m.withColumn("cats", cats)
    m = m.withColumn("path", F.when(F.size("cats") >= 2, F.expr("slice(cats, 2, size(cats) - 1)"))
                     .otherwise(F.array().cast("array<string>")))
    first, second = F.element_at("path", 1), F.element_at("path", 2)
    m = m.withColumn("platform", F.when(first.isin(CONTAINERS), second)
                     .when(first.isin(NON_PLATFORM), F.lit(None)).otherwise(first))

    # --- price: chỉ nhận chuỗi dạng $xx.xx (lấy giá đầu tiên nếu là khoảng giá)
    num = F.regexp_replace(F.regexp_extract(F.col("price"), r"\$\s*([0-9][0-9,]*\.?[0-9]*)", 1), ",", "")
    m = m.withColumn("price_num", F.when(num != "", num.cast("double")))
    m = m.withColumn("price_num", F.when((F.col("price_num") > 0) & (F.col("price_num") < 5000),
                                         F.col("price_num")))

    # --- title (cho demo)
    t = F.trim(F.regexp_replace(unescape(F.col("title")), r"\s+", " "))
    m = m.withColumn("title_clean", F.when((F.length(t) > 0) & (~t.rlike("<|getTime")), t)
                     .otherwise(F.col("item")))
    return m


def build_triples(m, items, price_bins: int):
    from pyspark.sql import functions as F

    ent = lambda prefix, c: F.concat(F.lit(prefix), c)  # noqa: E731
    item_e = ent("item::", F.col("item"))
    parts = []

    parts.append(m.filter(F.col("brand_clean").isNotNull()).select(
        item_e.alias("head"), F.lit("produced_by").alias("relation"),
        ent("brand::", F.col("brand_clean")).alias("tail"), F.lit("brand").alias("grp")))

    parts.append(m.filter(F.col("platform").isNotNull()).select(
        item_e.alias("head"), F.lit("on_platform").alias("relation"),
        ent("plat::", F.col("platform")).alias("tail"), F.lit("platform").alias("grp")))

    pe = m.filter(F.size("path") > 0).select("item", "path", F.posexplode("path").alias("pos", "name"))
    pe = pe.withColumn("node", ent("cat::", F.array_join(F.slice("path", F.lit(1), F.col("pos") + 1), ">")))
    pe = pe.withColumn("parent", F.when(F.col("pos") >= 1, ent(
        "cat::", F.array_join(F.slice("path", F.lit(1), F.col("pos")), ">"))))
    parts.append(pe.filter(F.col("pos") == F.size("path") - 1).select(
        item_e.alias("head"), F.lit("belongs_to").alias("relation"), F.col("node").alias("tail"),
        F.lit("category").alias("grp")))
    parts.append(pe.filter(F.col("parent").isNotNull()).select(
        F.col("node").alias("head"), F.lit("subcategory_of").alias("relation"),
        F.col("parent").alias("tail"), F.lit("category").alias("grp")).distinct())

    probs = [i / price_bins for i in range(1, price_bins)]
    edges = m.filter(F.col("price_num").isNotNull()).approxQuantile("price_num", probs, 0.001)
    bucket = F.lit(1)
    for e in edges:
        bucket = bucket + F.when(F.col("price_num") > e, 1).otherwise(0)
    parts.append(m.filter(F.col("price_num").isNotNull()).select(
        item_e.alias("head"), F.lit("price_range").alias("relation"),
        ent("price::q", bucket.cast("string")).alias("tail"), F.lit("price").alias("grp")))

    other_ok = items.withColumnRenamed("item", "other")
    for field, rel in (("also_buy", "also_bought"), ("also_view", "also_viewed")):
        pairs = (m.select("item", F.explode_outer(field).alias("other"))
                 .filter(F.col("other").isNotNull() & (F.col("other") != F.col("item")))
                 .join(other_ok, "other", "left_semi")
                 .select(F.least("item", "other").alias("a"), F.greatest("item", "other").alias("b"))
                 .distinct())   # KG vô hướng khi lấy hàng xóm -> gộp cặp (a,b) và (b,a)
        parts.append(pairs.select(ent("item::", F.col("a")).alias("head"), F.lit(rel).alias("relation"),
                                  ent("item::", F.col("b")).alias("tail"), F.lit(rel).alias("grp")))

    triples = parts[0]
    for p in parts[1:]:
        triples = triples.unionByName(p)
    return triples.distinct(), edges


def meta_quality(m) -> dict:
    from pyspark.sql import functions as F
    r = m.agg(
        F.count("*").alias("items"),
        F.sum(F.col("title").isNotNull().cast("int")).alias("has_meta"),
        F.sum((F.length(F.trim(F.coalesce("brand", F.lit("")))) > 0).cast("int")).alias("brand_raw_nonempty"),
        F.sum(F.col("brand").rlike(r"^\s*[Bb]y\s").cast("int")).alias("brand_with_by_prefix"),
        F.sum(F.col("brand_clean").isNotNull().cast("int")).alias("brand_valid_after_clean"),
        F.countDistinct("brand").alias("distinct_brand_raw"),
        F.countDistinct("brand_clean").alias("distinct_brand_clean"),
        F.sum((F.size(F.coalesce("category", F.array().cast("array<string>"))) > 0).cast("int")).alias("category_nonempty"),
        F.sum(F.exists(F.coalesce("category", F.array().cast("array<string>")),
                       lambda x: x.contains("<")).cast("int")).alias("category_with_html_junk"),
        F.sum(F.col("platform").isNotNull().cast("int")).alias("has_platform"),
        F.sum((F.length(F.coalesce("price", F.lit(""))) > 0).cast("int")).alias("price_raw_nonempty"),
        F.sum(F.col("price_num").isNotNull().cast("int")).alias("price_valid"),
        F.sum((F.size(F.coalesce("also_buy", F.array().cast("array<string>"))) > 0).cast("int")).alias("also_buy_nonempty"),
        F.sum((F.size(F.coalesce("also_view", F.array().cast("array<string>"))) > 0).cast("int")).alias("also_view_nonempty"),
    ).collect()[0].asDict()
    return r


def kg_stats(name: str, kg: pd.DataFrame, item_entities: set[str]) -> dict:
    deg = pd.concat([kg["head"], kg["tail"]]).value_counts()
    item_deg = deg.reindex(sorted(item_entities)).fillna(0)
    ents = set(kg["head"]) | set(kg["tail"]) | item_entities
    return {
        "variant": name,
        "triples": len(kg),
        "entities": len(ents),
        "non_item_entities": len(ents - item_entities),
        "relations": kg["relation"].nunique(),
        "items_with_edges_pct": round(100 * (item_deg > 0).mean(), 2),
        "item_degree_mean": round(item_deg.mean(), 2),
        "item_degree_median": float(item_deg.median()),
        "item_degree_p90": float(item_deg.quantile(0.9)),
        "max_entity_degree": int(deg.max()) if len(deg) else 0,
        "max_degree_entity": deg.idxmax() if len(deg) else None,
        **{f"n_{r}": int(c) for r, c in kg["relation"].value_counts().items()},
    }


def write_variant(name: str, kg: pd.DataFrame, items: list[str]) -> int:
    """Ghi tệp RecBole cho 1 biến thể. Trả về số item phải gắn self_loop.

    RecBole 1.2 (_filter_link) XÓA toàn bộ tương tác của item không xuất hiện trong .kg, và còn lỗi KeyError
    khi ánh xạ id trong trường hợp đó. Nếu để vậy, mỗi biến thể KG sẽ được đánh giá trên một tập dữ liệu
    khác nhau (so sánh không công bằng). Vì vậy item không có cạnh nào được gắn 1 cạnh
    (item::X, self_loop, self::X) tới thực thể RIÊNG của nó: item vẫn nằm trong KG nhưng không tạo liên kết giả
    giữa các item.
    """
    ds = f"{KG_PREFIX}{name}"
    out = DATASET_DIR / ds
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        shutil.copyfile(DATASET_DIR / DATASET_NAME / f"{DATASET_NAME}.{split}.inter",
                        out / f"{ds}.{split}.inter")
    in_kg = set(kg["head"]) | set(kg["tail"])
    orphans = [i for i in items if "item::" + i not in in_kg]
    if orphans:
        pad = pd.DataFrame({"head": ["item::" + i for i in orphans], "relation": "self_loop",
                            "tail": ["self::" + i for i in orphans]})
        kg = pd.concat([kg[["head", "relation", "tail"]], pad], ignore_index=True)
    k = kg[["head", "relation", "tail"]].copy()
    k.columns = ["head_id:token", "relation_id:token", "tail_id:token"]
    k.to_csv(out / f"{ds}.kg", sep="\t", index=False)
    link = pd.DataFrame({"item_id:token": items, "entity_id:token": ["item::" + i for i in items]})
    link.to_csv(out / f"{ds}.link", sep="\t", index=False)
    return len(orphans)


def main():
    args = parse_args()
    ensure_dirs()
    timer = Timer()
    spark = get_spark("s2_build_kg", master=args.master)
    from pyspark.sql import functions as F

    with timer("total"):
        inter = spark.read.parquet(str(PROC_DIR / "interactions.parquet"))
        items = inter.select("item").distinct().cache()
        n_items = items.count()
        log(f"Số item sau tiền xử lý: {n_items:,}")

        with timer("clean_meta"):
            m = clean_items(load_meta(spark, args.meta), items).cache()
            quality = meta_quality(m)
        log(f"Chất lượng metadata: {quality}")

        with timer("build_triples"):
            triples, price_edges = build_triples(m, items, args.price_bins)
            triples = triples.cache()
            n_triples = triples.count()
        log(f"Tổng số bộ ba: {n_triples:,}")

        with timer("write_parquet"):
            triples.write.mode("overwrite").parquet(str(PROC_DIR / "kg_triples.parquet"))
            (m.select("item", F.col("title_clean").alias("title"), F.col("brand_clean").alias("brand"),
                      "platform", F.array_join("path", " > ").alias("category"), "price_num")
             .write.mode("overwrite").parquet(str(PROC_DIR / "items.parquet")))

        with timer("export_variants"):
            kg_all = triples.toPandas()
            item_list = sorted(r["item"] for r in items.collect())
            item_entities = {"item::" + i for i in item_list}
            stats = []
            for v in args.variants:
                kg_v = kg_all[kg_all["grp"].isin(VARIANTS[v])]
                n_pad = write_variant(v, kg_v, item_list)
                stats.append({**kg_stats(v, kg_v, item_entities), "items_padded_self_loop": n_pad})
                log(f"  biến thể {v}: {len(kg_v):,} bộ ba")

    pd.DataFrame(stats).to_csv(TABLE_DIR / "kg_stats.csv", index=False)
    write_json({"meta_quality": quality, "price_bin_edges": price_edges,
                "variants": {k: VARIANTS[k] for k in args.variants}, "kg_stats": stats,
                "times_sec": timer.records}, TABLE_DIR / "s2_stats.json")
    print(pd.DataFrame(stats).T.to_string())
    spark.stop()


if __name__ == "__main__":
    main()

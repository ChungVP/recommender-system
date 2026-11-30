"""Tạo SparkSession dùng chung, xử lý các bẫy khi chạy Spark trên Windows.

- Windows cần winutils.exe + hadoop.dll để ghi Parquet: setup_env.ps1 tải về hadoop/bin.
- Spark 4.x chạy được với Java 17/21 (máy đang có JDK 21).
- PYSPARK_PYTHON trỏ về đúng python của env conda để worker không dùng nhầm Python 3.14 hệ thống.
"""
from __future__ import annotations

import os
import sys

from common import ROOT


def get_spark(app: str = "kgrec", master: str | None = None,
              driver_memory: str | None = None, shuffle_partitions: int | None = None):
    hadoop_home = ROOT / "hadoop"
    if os.name == "nt" and (hadoop_home / "bin" / "winutils.exe").exists():
        os.environ.setdefault("HADOOP_HOME", str(hadoop_home))
        os.environ["PATH"] = str(hadoop_home / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    from pyspark.sql import SparkSession

    master = master or os.environ.get("SPARK_MASTER", "local[*]")
    if shuffle_partitions is None and "SPARK_SHUFFLE_PARTITIONS" not in os.environ:
        # số partition cố định quá lớn so với số lõi -> hàng trăm task tí hon mỗi vòng k-core (local[1] chậm gấp
        # nhiều lần). Dùng ~4 partition mỗi lõi để thí nghiệm strong scaling đo đúng khả năng song song.
        inside = master[master.find("[") + 1:master.find("]")] if "[" in master else "*"
        cores = (os.cpu_count() or 4) if inside in ("*", "") else int(inside.split(",")[0])
        shuffle_partitions = max(4, 4 * cores)
    spark = (
        SparkSession.builder.appName(app)
        .master(master)
        .config("spark.driver.memory", driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "8g"))
        .config("spark.sql.shuffle.partitions",
                str(shuffle_partitions or os.environ["SPARK_SHUFFLE_PARTITIONS"]))
        .config("spark.sql.adaptive.enabled", "true")
        # Spark 4 bật ANSI mặc định: cast chuỗi rác / element_at ngoài biên sẽ ném lỗi thay vì trả null.
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark

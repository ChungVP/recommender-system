"""Đường dẫn và tiện ích dùng chung cho toàn bộ pipeline.

Mọi script đọc/ghi trong thư mục làm việc WORK (mặc định work/ trong thư mục dự án).
Đặt biến môi trường KGREC_WORK để tách dữ liệu thật và dữ liệu giả (smoke test):
    $env:KGREC_WORK = "<thư mục dự án>/work_synth"
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # thư mục gốc dự án
WORK = Path(os.environ.get("KGREC_WORK", ROOT / "work")).resolve()

RAW_DIR = Path(os.environ.get("KGREC_RAW", WORK / "raw"))
PROC_DIR = WORK / "processed"                       # Parquet trung gian
DATASET_DIR = WORK / "dataset"                      # tệp nguyên tử RecBole
OUT_DIR = WORK / "outputs"
RESULTS_FILE = OUT_DIR / "results" / "runs.jsonl"   # mỗi lần chạy mô hình = 1 dòng
TOPK_DIR = OUT_DIR / "topk"                         # top-K của từng user cho từng lần chạy
EMB_DIR = OUT_DIR / "emb"                           # embedding user/relation của KGCN (cho giải thích)
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
CONFIG_DIR = ROOT / "configs"

DATASET_NAME = "vg"          # bộ không KG (Pop, BPR, LightGCN, ALS)
KG_PREFIX = "vg_"            # vg_full, vg_attr, ... (mô hình dùng KG)

RATINGS_FILE = "Video_Games.csv"
META_FILE = "meta_Video_Games.json.gz"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROC_DIR, DATASET_DIR, OUT_DIR, RESULTS_FILE.parent,
              TOPK_DIR, EMB_DIR, TABLE_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Timer:
    """Ghi lại thời gian từng bước: with timer('kcore'): ..."""

    def __init__(self):
        self.records: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.records[name] = round(time.perf_counter() - t0, 3)
            print(f"[time] {name}: {self.records[name]:.2f}s", flush=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

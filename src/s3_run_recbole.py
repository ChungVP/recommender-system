"""Bước 3: huấn luyện + đánh giá các mô hình RecBole trên CÙNG tập chia, lưu kết quả để phân tích.

Mỗi lần chạy (mô hình × dataset × cấu hình × seed) ghi:
  - 1 dòng vào outputs/results/runs.jsonl (độ đo RecBole trên valid/test, thời gian, số tham số, bộ nhớ GPU)
  - outputs/topk/<run_id>.parquet  : top-K của từng user kiểm tra -> s5 chấm lại bằng evaluator CHUNG
  - outputs/emb/<run_id>.npz       : (KGCN/KGNNLS) embedding user & quan hệ -> điểm π_ur cho giải thích

Ví dụ:
  python s3_run_recbole.py --models Pop BPR LightGCN --datasets vg --seeds 2020 2021 2022
  python s3_run_recbole.py --models KGCN CKE KGIN --datasets vg_attr vg_full --seeds 2020 2021 2022
  python s3_run_recbole.py --models KGCN --datasets vg_attr --tag sens \\
         --grid neighbor_sample_size=2,4,8,16 n_iter=1,2,3
  python s3_run_recbole.py --models KGCN --datasets vg_attr --tag tune \\
         --grid learning_rate=0.001,0.0005 reg_weight=1e-7,1e-5 --no-export
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml

from common import (CONFIG_DIR, DATASET_DIR, EMB_DIR, OUT_DIR, RESULTS_FILE, TOPK_DIR, append_jsonl,
                    ensure_dirs, log, read_jsonl)

# torch >= 2.6 đổi mặc định torch.load(weights_only=True) -> RecBole 1.2 không nạp lại được checkpoint
_orig_load = torch.load


def _load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)


torch.load = _load_compat


def _patch_recbole():
    """Lỗi RecBole 1.2.0: KnowledgeBasedDataLoader không kế thừa AbstractDataLoader nên thiếu thuộc tính
    `dataset` (các loader khác chuyển hướng dataset -> _dataset). Evaluator gọi train_data.dataset khi tính
    ItemCoverage/AveragePopularity/GiniIndex -> mọi mô hình KG lỗi AttributeError. Thêm property tương đương."""
    from recbole.data.dataloader.knowledge_dataloader import KnowledgeBasedDataLoader
    if not hasattr(KnowledgeBasedDataLoader, "dataset"):
        KnowledgeBasedDataLoader.dataset = property(lambda self: self._dataset)


_patch_recbole()

KG_MODELS = {"KGCN", "KGNNLS", "KGAT", "KGIN", "CKE", "RippleNet", "CFKG", "KTUP", "MKR", "MCCLK"}
HEAVY_FULLSORT = {"KGCN", "KGNNLS", "RippleNet"}   # tính biểu diễn item riêng theo từng user


def parse_kv(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def expand_grid(items: list[str]) -> list[dict]:
    if not items:
        return [{}]
    keys, values = [], []
    for it in items:
        k, v = it.split("=", 1)
        keys.append(k)
        values.append([yaml.safe_load(x) for x in v.split(",")])
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="mặc định: vg cho mô hình không KG, vg_attr cho mô hình KG")
    p.add_argument("--seeds", nargs="+", type=int, default=[2020])
    p.add_argument("--tag", default="main")
    p.add_argument("--override", nargs="*", default=[], help="key=value (áp cho mọi lần chạy)")
    p.add_argument("--grid", nargs="*", default=[], help="key=v1,v2 ... (tích Descartes)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--no-export", action="store_true", help="không xuất top-K (chạy dò siêu tham số)")
    p.add_argument("--export-chunk", type=int, default=None, help="số user mỗi lần xuất top-K")
    p.add_argument("--force", action="store_true", help="chạy lại cả khi run_id đã có kết quả")
    return p.parse_args()


def make_run_id(model, dataset, tag, params: dict, seed) -> str:
    h = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6] if params else "default"
    return f"{model}__{dataset}__{tag}__{h}__s{seed}"


def build_config(model: str, dataset: str, seed: int, params: dict, device: str):
    from recbole.config import Config

    files = [str(CONFIG_DIR / "common.yaml")]
    if model in KG_MODELS:
        files.append(str(CONFIG_DIR / "kg.yaml"))
    mfile = CONFIG_DIR / "models" / f"{model}.yaml"
    if mfile.exists():
        files.append(str(mfile))
    cfg = {"seed": seed, "data_path": str(DATASET_DIR), "checkpoint_dir": str(OUT_DIR / "saved"),
           "use_gpu": device == "cuda", "gpu_id": "0", **params}
    return Config(model=model, dataset=dataset, config_file_list=files, config_dict=cfg)


@torch.no_grad()
def export_topk(model, dataset, test_data, user_tokens, k: int, device, chunk: int) -> pd.DataFrame:
    from recbole.utils.case_study import full_sort_topk

    uids = dataset.token2id(dataset.uid_field, list(user_tokens))
    frames = []
    for s in range(0, len(uids), chunk):
        batch = uids[s:s + chunk]
        scores, iids = full_sort_topk(batch, model, test_data, k=k, device=device)
        items = dataset.id2token(dataset.iid_field, iids.cpu().numpy())
        n = len(batch)
        frames.append(pd.DataFrame({
            "user": np.repeat(np.asarray(user_tokens[s:s + chunk], dtype=object), k),
            "rank": np.tile(np.arange(1, k + 1), n),
            "item": np.asarray(items).ravel(),
            "score": scores.cpu().numpy().ravel(),
        }))
    return pd.concat(frames, ignore_index=True)


def run_one(model_name, dataset_name, seed, params, args, run_id) -> dict:
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_logger, init_seed

    if model_name == "Pop":
        # Pop "học" xong sau 1 epoch; eval_step > 1 khiến không có lần đánh giá nào -> không có checkpoint
        params = {**params, "epochs": 1, "eval_step": 1}
    config = build_config(model_name, dataset_name, seed, params, args.device)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    # Bảo đảm so sánh công bằng: RecBole KHÔNG được âm thầm bỏ tương tác (vd item không có trong KG)
    expected = sum(sum(1 for _ in open(DATASET_DIR / dataset_name / f"{dataset_name}.{s}.inter",
                                       encoding="utf-8")) - 1 for s in ("train", "valid", "test"))
    if dataset.inter_num != expected:
        raise RuntimeError(f"RecBole còn {dataset.inter_num} tương tác, khác {expected} trong tệp .inter "
                           f"-> tập đánh giá khác các mô hình khác. Kiểm tra biến thể KG / tệp .link.")
    if model_name in HEAVY_FULLSORT and "eval_batch_size" not in params:
        # Full-sort của KGCN: bộ nhớ ~ số_user_mỗi_lượt × n_items × (1+K+..+K^H) × d × 4 byte × ~6 (trung gian).
        # Tự chọn số user mỗi lượt theo ngân sách VRAM -> ít vòng lặp Python hơn, nhanh hơn nhiều so với 2 user/lượt.
        K = int(config["neighbor_sample_size"] or 8) if "neighbor_sample_size" in config else 8
        H = int(config["n_iter"] or 1) if "n_iter" in config else 1
        d = int(config["embedding_size"] or 64)
        per_user = dataset.item_num * sum(K ** h for h in range(H + 1)) * d * 4 * 6
        users_per_batch = int(max(1, min(256, (2.5 * 2**30) // per_user)))   # ~2,5 GB VRAM (GPU 4GB)
        config["eval_batch_size"] = users_per_batch * dataset.item_num
        log(f"    eval_batch_size tự động = {users_per_batch} user/lượt (K={K}, H={H})")
    train_data, valid_data, test_data = data_preparation(config, dataset)
    init_seed(config["seed"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    # đếm epoch + đo riêng thời gian huấn luyện thuần (không tính lúc đánh giá valid)
    epoch_times = []
    orig_train_epoch = trainer._train_epoch

    def timed_train_epoch(*a, **k):
        t0 = time.perf_counter()
        out = orig_train_epoch(*a, **k)
        epoch_times.append(time.perf_counter() - t0)
        return out

    trainer._train_epoch = timed_train_epoch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    best_valid_score, best_valid = trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    test_time = time.perf_counter() - t0

    rec = {
        "run_id": run_id, "model": model_name, "dataset": dataset_name, "tag": args.tag, "seed": seed,
        "params": params, "best_valid_score": float(best_valid_score),
        "valid": {k: float(v) for k, v in dict(best_valid).items()},
        "test_recbole": {k: float(v) for k, v in dict(test_result).items()},
        "fit_time_s": round(fit_time, 2), "epochs": len(epoch_times),
        "train_time_s": round(sum(epoch_times), 2),
        "time_per_epoch_s": round(float(np.mean(epoch_times)), 3) if epoch_times else None,
        "test_eval_time_s": round(test_time, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
        "device": str(config["device"]), "n_users": dataset.user_num, "n_items": dataset.item_num,
        "saved_model": trainer.saved_model_file,
    }
    if model_name in KG_MODELS:
        rec["n_entities"] = dataset.entity_num
        rec["n_relations"] = dataset.relation_num
        rec["n_kg_triples"] = len(dataset.kg_feat) if getattr(dataset, "kg_feat", None) is not None else None

    if not args.no_export:
        test_file = DATASET_DIR / dataset_name / f"{dataset_name}.test.inter"
        users = pd.read_csv(test_file, sep="\t", dtype=str)["user_id:token"].unique()
        chunk = args.export_chunk or (max(1, config["eval_batch_size"] // dataset.item_num)
                                      if model_name in HEAVY_FULLSORT else 512)
        t0 = time.perf_counter()
        topk = export_topk(model, dataset, test_data, users, args.topk, config["device"], chunk)
        rec["export_time_s"] = round(time.perf_counter() - t0, 2)
        path = TOPK_DIR / f"{run_id}.parquet"
        topk.to_parquet(path, index=False)
        rec["topk_file"] = str(path)

        if model_name in {"KGCN", "KGNNLS"}:
            rel_tokens = list(dataset.field2id_token[dataset.relation_field])
            user_tokens = list(dataset.field2id_token[dataset.uid_field])
            rel_w = model.relation_embedding.weight.detach().cpu().numpy()
            usr_w = model.user_embedding.weight.detach().cpu().numpy()
            n_r = min(len(rel_tokens), len(rel_w))
            path = EMB_DIR / f"{run_id}.npz"
            np.savez_compressed(path, user_tokens=np.array(user_tokens, dtype=object), user_emb=usr_w,
                                relation_tokens=np.array(rel_tokens[:n_r], dtype=object),
                                relation_emb=rel_w[:n_r])
            rec["emb_file"] = str(path)

    del model, trainer, train_data, valid_data, test_data, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main():
    args = parse_args()
    import sys
    sys.argv = sys.argv[:1]   # RecBole Config tự đọc sys.argv -> xóa để không bị ghi đè cấu hình ngoài ý muốn
    ensure_dirs()
    done = {r["run_id"] for r in read_jsonl(RESULTS_FILE)}
    base = parse_kv(args.override)
    for model_name in args.models:
        datasets = args.datasets or (["vg_attr"] if model_name in KG_MODELS else ["vg"])
        for ds in datasets:
            if model_name in KG_MODELS and ds == "vg":
                log(f"Bỏ qua {model_name} trên '{ds}' (mô hình KG cần dataset vg_<biến thể>)")
                continue
            for grid_params in expand_grid(args.grid):
                params = {**base, **grid_params}
                for seed in args.seeds:
                    run_id = make_run_id(model_name, ds, args.tag, params, seed)
                    if run_id in done and not args.force:
                        log(f"Đã có kết quả, bỏ qua: {run_id}")
                        continue
                    log(f"=== CHẠY {run_id}  params={params}")
                    try:
                        rec = run_one(model_name, ds, seed, params, args, run_id)
                    except torch.cuda.OutOfMemoryError:
                        log("Hết VRAM: giảm eval_batch_size (--override eval_batch_size=20000) "
                            "hoặc chạy --device cpu")
                        raise
                    append_jsonl(rec, RESULTS_FILE)
                    t = rec["test_recbole"]
                    log(f"    test NDCG@10={t.get('ndcg@10')}  Recall@10={t.get('recall@10')}  "
                        f"epochs={rec['epochs']}  train={rec['train_time_s']}s")


if __name__ == "__main__":
    main()

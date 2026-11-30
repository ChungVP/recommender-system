# Hệ thống gợi ý dựa trên đồ thị tri thức (KGCN) – Amazon Video Games 2018

Mã nguồn thực nghiệm của báo cáo cuối kỳ môn Dữ liệu lớn, Nhóm 02.

- Tiền xử lý dữ liệu và xây dựng đồ thị tri thức (KG) chạy trên **Apache Spark**.
- Các mô hình gợi ý được huấn luyện bằng **RecBole**: KGCN, CKE, KGIN, RippleNet, BPR, LightGCN, Pop.
- Mô hình ALS chạy bằng **Spark MLlib**.
- Mọi mô hình dùng chung một tập chia dữ liệu và chung một bộ đánh giá.
- Có ứng dụng demo **Streamlit**, giải thích gợi ý bằng đường đi trên KG.

```
Video_Games.csv (2,57 triệu dòng) ─┐                       ┌─ Pop / BPR / LightGCN       (RecBole, không KG)
                                   ├─ s1 Spark ─ s2 Spark ─┼─ KGCN / CKE / KGIN / RippleNet (RecBole, có KG)
meta_Video_Games.json.gz ──────────┘  (lọc, chia)  (KG)    └─ ALS                          (Spark MLlib)
                                                                │ top-K của từng người dùng
                                         s5 đánh giá chung ◄────┘ ─► bảng + hình
                                         s6 khả năng mở rộng Spark    explain.py ─► app Streamlit
```

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `setup_env.ps1`, `requirements.txt` | Tạo môi trường conda `kgrec` (Python 3.10) và tải winutils cho Spark trên Windows |
| `download_data.ps1` | Tải dữ liệu Amazon Review Data 2018 (Video Games) vào `work/raw/` |
| `run_all.ps1` | Chạy toàn bộ pipeline từ s1 đến s6 |
| `configs/` | Cấu hình RecBole: chung, KG, từng mô hình |
| `src/common.py` | Đường dẫn dùng chung (biến môi trường `KGREC_WORK`) |
| `src/spark_session.py` | Khởi tạo SparkSession cho Windows |
| `src/s1_preprocess.py` | Spark: làm sạch, loại trùng, giữ đánh giá ≥ 4, lọc 5-core lặp, chia leave-one-out theo thời gian |
| `src/s2_build_kg.py` | Spark: làm sạch metadata, sinh bộ ba, 8 biến thể KG, thống kê |
| `src/s3_run_recbole.py` | Huấn luyện mô hình RecBole, xuất top-K và embedding |
| `src/s4_spark_als.py` | ALS phản hồi ngầm trên Spark MLlib |
| `src/evaluator.py` | Độ đo NDCG, HitRate, MRR, Coverage, Gini, độ phổ biến, đuôi dài |
| `src/explain.py` | Tìm đường giải thích ≤ 3 bước trên KG, xếp hạng theo trọng số quan hệ π_u(r) của KGCN |
| `src/s5_analysis.py` | Tổng hợp bảng, hình, kiểm định thống kê |
| `src/s6_scalability.py` | Đo thời gian Spark theo số lõi và kích thước dữ liệu, so sánh với pandas |
| `src/make_synthetic.py` | Sinh dữ liệu giả để chạy thử nhanh |
| `src/plotstyle.py` | Kiểu vẽ biểu đồ |
| `app/streamlit_app.py` | Ứng dụng demo |
| `work/outputs/tables/`, `work/outputs/figures/`, `work/outputs/results/runs.jsonl` | **Kết quả đã chạy** dùng trong báo cáo |

Dữ liệu thô, dữ liệu trung gian, mô hình đã huấn luyện và embedding (khoảng 1,2 GB) không kèm theo. Các thư mục này được sinh lại khi chạy pipeline.

## Cài đặt (Windows 10/11, một lần)

Yêu cầu: Miniconda, JDK 17 hoặc 21. GPU NVIDIA là tùy chọn; nếu không có GPU, thêm `-Device cpu` khi chạy.

```powershell
cd <thư mục dự án>
.\setup_env.ps1
conda activate kgrec
```

| Thư viện | Phiên bản | Lý do ghim |
|---|---|---|
| Python | 3.10 | RecBole 1.2 chưa hỗ trợ Python mới hơn |
| torch | 2.4.1 (CUDA 12.1) | từ torch 2.6, `weights_only=True` khiến RecBole không nạp lại được checkpoint |
| numpy / scipy | 1.26.4 / 1.11.4 | RecBole 1.2 chưa chạy với numpy 2; scipy ≥ 1.12 bỏ `dok_matrix._update` |
| pyspark | 4.0.x | hỗ trợ Java 17/21 |
| winutils | hadoop-3.3.6 | Spark trên Windows cần nó để ghi Parquet |

## Chạy

```powershell
.\run_all.ps1 -Synthetic   # chạy thử trên dữ liệu giả, khoảng 5–10 phút
.\download_data.ps1        # tải dữ liệu thật
.\run_all.ps1 -Fast        # cấu hình đã dùng cho báo cáo: 1 seed, khoảng 3–5 giờ trên RTX 3050 4GB
.\run_all.ps1              # cấu hình đầy đủ: 3 seed, khoảng 1 ngày
```

Có thể chạy lại `run_all.ps1` bất cứ lúc nào; các lần chạy đã có trong `runs.jsonl` sẽ được bỏ qua. Nếu GPU hết bộ nhớ, thêm `-Device cpu`.

Chạy từng bước (trong thư mục `src/`):

| Bước | Lệnh | Mục báo cáo |
|---|---|---|
| s1 | `python s1_preprocess.py` | 1.4.1, 1.4.2 |
| s2 | `python s2_build_kg.py` | 1.3.2.2, 1.4.1 |
| s3 | `python s3_run_recbole.py --models KGCN --datasets vg_attr vg_full --seeds 2020` | 1.5.2–1.5.5 |
| s4 | `python s4_spark_als.py` | 1.5.2 |
| s6 | `python s6_scalability.py` | 1.5.6 |
| s5 | `python s5_analysis.py` → `work/outputs/tables/SUMMARY.md`, `work/outputs/figures/` | 1.5 |

Demo (cần chạy xong pipeline để có top-K và embedding):

```powershell
streamlit run app\streamlit_app.py
```

## Thiết kế thực nghiệm

- **Dữ liệu:** dùng tệp ratings-only (2.565.349 dòng). Spark loại trùng, giữ đánh giá ≥ 4 làm phản hồi ngầm, lọc 5-core lặp đến hội tụ. Kết quả còn 291.662 tương tác, 33.621 người dùng, 12.418 sản phẩm.
- **Chia dữ liệu:** leave-one-out theo thời gian. Tương tác cuối của mỗi người dùng vào test, tương tác áp chót vào valid, còn lại vào train.
- **Đánh giá:** xếp hạng toàn bộ sản phẩm (full ranking), che các sản phẩm đã có trong train và valid. Chọn mô hình theo NDCG@10 trên valid. Báo cáo kết quả test với K = 10 và 20. So sánh từng cặp mô hình bằng paired t-test và Wilcoxon trên NDCG@10 của từng người dùng.
- **KG:** 7 quan hệ: produced_by, on_platform, belongs_to, subcategory_of, price_range, also_bought, also_viewed. Biến thể `attr` chỉ dùng thuộc tính. Biến thể `full` thêm hai quan hệ hành vi. Các biến thể ablation bỏ lần lượt từng nhóm quan hệ.

## Lỗi môi trường đã xử lý

| Lỗi | Cách xử lý |
|---|---|
| `No module named 'kmeans_pytorch'` | RecBole 1.2 luôn import gói này, nên đã thêm vào `requirements.txt` |
| `'KnowledgeBasedDataLoader' object has no attribute 'dataset'` | Vá trong `s3_run_recbole._patch_recbole()` |
| KGAT cần DGL, mà DGL không có bản Windows | Thay KGAT bằng KGIN và RippleNet |
| KGIN cần `torch_scatter` | `setup_env.ps1` cài wheel PyG cho torch 2.4 + cu121 |
| RecBole âm thầm xóa tương tác của sản phẩm không có cạnh KG | s2 thêm cạnh `self_loop`; s3 dừng nếu RecBole làm rơi bất kỳ tương tác nào |

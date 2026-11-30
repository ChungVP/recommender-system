# Chạy TOÀN BỘ thực nghiệm theo thứ tự ƯU TIÊN (bảng chính trước, phụ sau) rồi phân tích.
#   .\run_all.ps1 -Synthetic          # smoke test trên dữ liệu giả, vài phút, 5 epoch
#   .\run_all.ps1 -Fast               # dữ liệu thật, rút gọn: 1 seed, ít lần chạy (~3-5 giờ)
#   .\run_all.ps1                     # dữ liệu thật đầy đủ: 3 seed (~1 ngày)
#   .\run_all.ps1 -Device cpu         # nếu GPU hết bộ nhớ
#   .\run_all.ps1 -SkipScalability    # bỏ qua thí nghiệm mở rộng Spark
#   .\run_all.ps1 -Rebuild            # buộc chạy lại s1, s2 dù đã có kết quả
# Chạy lại được bất cứ lúc nào: lần chạy đã có trong runs.jsonl được bỏ qua.
# Hết giờ? Ctrl+C rồi chạy:  cd src ; python s5_analysis.py   -> có bảng/hình từ những gì đã chạy xong.
param([switch]$Synthetic, [switch]$Fast, [switch]$SkipScalability, [switch]$Rebuild, [string]$Device = "cuda")
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Push-Location "$root\src"   # luôn quay về thư mục cũ khi kết thúc, kể cả khi lỗi (xem finally)
try {

function Invoke-Step([string]$title, [string[]]$cmdArgs) {
    Write-Host "`n==================== $title  [$(Get-Date -Format HH:mm)] ====================" -ForegroundColor Cyan
    & python @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Bước '$title' lỗi (exit $LASTEXITCODE)" }
}

# Mặc định = cấu hình đầy đủ
$seeds = @("2020", "2021", "2022"); $ov = @()
$ovHeavy = $null      # lịch đánh giá riêng cho mô hình nặng (KGCN, RippleNet); $null = dùng $ov
$kgMainDatasets = @("vg_attr", "vg_full")
$kgOtherModels = @("CKE", "KGIN", "RippleNet"); $kgOtherDatasets = @("vg_attr", "vg_full")
$aggs = @("concat", "neighbor")
$ablation = @("vg_attr_no_brand", "vg_attr_no_platform", "vg_attr_no_category", "vg_attr_no_price", "vg_attr_ab", "vg_behavior")
# Chi phí mỗi cặp (user,item) ~ 1+K+...+K^H hàng xóm: H=3,K=16 ~ 4.400 -> không khả thi trên GPU 4GB.
$sensGrids = @(@("neighbor_sample_size=2,4,8,16", "n_iter=1,2"), @("neighbor_sample_size=2,4", "n_iter=3"))
$alsArgs = @("--seeds", "2020", "2021", "2022")
$scalArgs = @()

if ($Synthetic) {
    $env:KGREC_WORK = "$root\work_synth"
    $Rebuild = $true
    Invoke-Step "Sinh dữ liệu giả" @("make_synthetic.py", "--out", "$env:KGREC_WORK\raw")
    $seeds = @("2020"); $ov = @("epochs=5", "stopping_step=2")
    $kgOtherDatasets = @("vg_attr")
    $alsArgs = @("--ranks", "16", "--regs", "0.1", "--alphas", "10", "--seeds", "2020", "--max-iter", "5")
    $scalArgs = @("--cores", "1", "2", "4", "--fractions", "0.5", "1.0", "--scale-ups", "2", "--repeats", "1")
    $sensGrids = @(,@("neighbor_sample_size=4,8", "n_iter=1,2"))
} elseif ($Fast) {
    $env:KGREC_WORK = "$root\work"
    $seeds = @("2020")
    # tối đa 60 epoch, đánh giá valid mỗi 3 epoch, dừng sớm sau 3 lần không cải thiện
    $ov = @("epochs=60", "eval_step=3", "stopping_step=3")
    # KGCN/RippleNet: mỗi lần đánh giá valid full-sort mất ~80 s (vs ~3 s/epoch huấn luyện) -> đánh giá mỗi 10 epoch
    $ovHeavy = @("epochs=60", "eval_step=10", "stopping_step=2")
    $kgOtherDatasets = @("vg_attr")
    $ablation = @("vg_attr_no_brand", "vg_attr_no_platform", "vg_attr_no_category")
    # K=8,H=1 lấy từ lần chạy chính (s5 tự gộp); H=2 chỉ với K=4 (K=8,H=2 nặng gấp ~8 lần)
    $sensGrids = @(@("neighbor_sample_size=2,4,16", "n_iter=1"), @("neighbor_sample_size=4", "n_iter=2"))
    $alsArgs = @("--ranks", "32", "64", "--regs", "0.1", "--alphas", "10", "40", "--seeds", "2020")
    $scalArgs = @("--cores", "1", "4", "16", "--fractions", "0.25", "1.0", "--scale-ups", "4", "--repeats", "1")
} else {
    $env:KGREC_WORK = "$root\work"
}
Write-Host "Thư mục làm việc: $env:KGREC_WORK"

if ($Rebuild -or -not (Test-Path "$env:KGREC_WORK\dataset\vg\vg.test.inter")) {
    Invoke-Step "s1 Tiền xử lý (Spark)" @("s1_preprocess.py")
} else { Write-Host "Đã có kết quả s1 -> bỏ qua (dùng -Rebuild để chạy lại)" -ForegroundColor Yellow }
if ($Rebuild -or -not (Test-Path "$env:KGREC_WORK\dataset\vg_attr\vg_attr.kg")) {
    Invoke-Step "s2 Xây dựng KG (Spark)" @("s2_build_kg.py")
} else { Write-Host "Đã có kết quả s2 -> bỏ qua (dùng -Rebuild để chạy lại)" -ForegroundColor Yellow }

if ($null -eq $ovHeavy) { $ovHeavy = $ov }
$common = @("--seeds") + $seeds + @("--device", $Device)
# 1) bảng so sánh chính
Invoke-Step "s3 Baseline không KG" (@("s3_run_recbole.py", "--models", "Pop", "BPR", "LightGCN", "--datasets", "vg", "--override") + $ov + $common)
Invoke-Step "s3 KGCN (attr, full)" (@("s3_run_recbole.py", "--models", "KGCN", "--datasets") + $kgMainDatasets + @("--override") + $ovHeavy + $common)
Invoke-Step "s4 ALS (Spark MLlib)" (@("s4_spark_als.py") + $alsArgs)
Invoke-Step "s3 Mô hình KG khác (CKE, KGIN)" (@("s3_run_recbole.py", "--models") + ($kgOtherModels | Where-Object { $_ -ne "RippleNet" }) + @("--datasets") + $kgOtherDatasets + @("--override") + $ov + $common)
if ($kgOtherModels -contains "RippleNet") {
    Invoke-Step "s3 RippleNet" (@("s3_run_recbole.py", "--models", "RippleNet", "--datasets") + $kgOtherDatasets + @("--override") + $ovHeavy + $common)
}
Invoke-Step "s5 Phân tích (lần 1: bảng chính)" @("s5_analysis.py")
# 2) ablation + aggregator
Invoke-Step "s3 Ablation KG" (@("s3_run_recbole.py", "--models", "KGCN", "--datasets") + $ablation + @("--override") + $ovHeavy + $common)
foreach ($agg in $aggs) {
    Invoke-Step "s3 KGCN aggregator=$agg" (@("s3_run_recbole.py", "--models", "KGCN", "--datasets", "vg_attr", "--override") + $ovHeavy + @("aggregator=$agg") + $common)
}
# 3) độ nhạy
foreach ($g in $sensGrids) {
    Invoke-Step "s3 Độ nhạy ($($g -join ' '))" (@("s3_run_recbole.py", "--models", "KGCN", "--datasets", "vg_attr", "--tag", "sens", "--seeds", "2020", "--device", $Device, "--override") + $ovHeavy + @("--grid") + $g)
}
# 4) khả năng mở rộng Spark (chạy sau cùng để không tranh CPU với các bước khác)
if (-not $SkipScalability) { Invoke-Step "s6 Khả năng mở rộng" (@("s6_scalability.py") + $scalArgs) }
Invoke-Step "s5 Phân tích & vẽ hình (đầy đủ)" @("s5_analysis.py")

Write-Host "`nHoàn tất. Bảng: $env:KGREC_WORK\outputs\tables\SUMMARY.md ; Hình: $env:KGREC_WORK\outputs\figures" -ForegroundColor Green
Write-Host "Demo: `$env:KGREC_WORK='$env:KGREC_WORK'; streamlit run $root\app\streamlit_app.py"
} finally {
    Pop-Location
}

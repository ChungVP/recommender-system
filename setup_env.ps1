# Cài môi trường cho toàn bộ thực nghiệm (Windows + Anaconda/Miniconda + GPU NVIDIA).
# Chạy trong "Anaconda PowerShell Prompt":
#     cd <thư mục dự án> ; .\setup_env.ps1
# Chạy lại an toàn: bước nào đã xong sẽ được bỏ qua / pip chỉ cài phần còn thiếu.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Native([string]$title, [scriptblock]$cmd) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "Bước '$title' lỗi (exit $LASTEXITCODE). Chạy lại .\setup_env.ps1 sau khi xử lý." }
}

$envExists = (conda env list) -match "^\s*kgrec\s"
if ($envExists) {
    Write-Host "Môi trường kgrec đã tồn tại -> bỏ qua bước tạo" -ForegroundColor Yellow
} else {
    Invoke-Native "1/4 Tạo môi trường kgrec (Python 3.10)" { conda create -n kgrec python=3.10 -y }
}

# --no-capture-output: hiện tiến độ tải thay vì im lặng tới khi xong
# torch < 2.6 (RecBole 1.2 lỗi với weights_only mặc định của torch >= 2.6); bản CUDA 12.1 cho RTX 3050 (~2,5 GB)
Invoke-Native "2/4 Cài PyTorch 2.4.1 + CUDA 12.1 (tải ~2,5 GB, có thể mất 10-30 phút)" {
    conda run --no-capture-output -n kgrec python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
}
Invoke-Native "3/4 Cài RecBole, PySpark và các thư viện khác" {
    conda run --no-capture-output -n kgrec python -m pip install -r requirements.txt
}
# KGIN cần torch_scatter: lấy wheel dựng sẵn cho Windows khớp torch 2.4 + CUDA 12.1 từ kho PyG.
# (KGAT của RecBole cần DGL — DGL không còn bản Windows, nên thực nghiệm dùng KGIN/RippleNet thay thế.)
Invoke-Native "3b/4 Cài torch_scatter cho KGIN" {
    conda run --no-capture-output -n kgrec python -m pip install --only-binary=:all: torch_scatter -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
}

# winutils + hadoop.dll: bắt buộc để Spark ghi Parquet trên Windows
Write-Host "`n=== 4/4 winutils cho Spark ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force hadoop\bin | Out-Null
$base = "https://github.com/cdarlint/winutils/raw/master/hadoop-3.3.6/bin"
foreach ($f in "winutils.exe", "hadoop.dll") {
    if (-not (Test-Path "hadoop\bin\$f")) { curl.exe -L -o "hadoop\bin\$f" "$base/$f" } else { Write-Host "Đã có hadoop\bin\$f" }
}

Invoke-Native "Kiểm tra" {
    conda run --no-capture-output -n kgrec python -c "import torch, recbole, pyspark; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('recbole', recbole.__version__, '| pyspark', pyspark.__version__)"
}
java -version
Write-Host "`nXong. Kích hoạt môi trường: conda activate kgrec" -ForegroundColor Green

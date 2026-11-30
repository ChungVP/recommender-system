# Tải Amazon Review Data 2018 — nhóm Video Games (+ tùy chọn Electronics cho thí nghiệm mở rộng).
# Trang gốc: https://nijianmo.github.io/amazon/  (link jmcauley.ucsd.edu trên trang có thể không phản hồi,
# mirror mcauleylab.ucsd.edu dưới đây đã kiểm tra hoạt động ngày 30/11/2026)
#
# Máy chủ hay ngắt kết nối giữa chừng -> script:
#   - tải vào tệp .part, TỰ THỬ LẠI và TẢI TIẾP từ chỗ bị ngắt (curl -C -)
#   - chỉ đổi tên thành tệp chính khi đã tải đủ và kiểm tra hợp lệ (gzip/số dòng)
#   - cứ chạy lại script nếu vẫn lỗi: phần đã tải không bị mất
param([switch]$Electronics)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$raw = "work\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
$base = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2"
$files = @(
    @("$base/categoryFilesSmall/Video_Games.csv", "Video_Games.csv"),            # ratings-only 2.565.349 dòng
    @("$base/metaFiles2/meta_Video_Games.json.gz", "meta_Video_Games.json.gz")   # metadata 84.893 sản phẩm (~51 MB)
)
if ($Electronics) { $files += ,@("$base/categoryFilesSmall/Electronics.csv", "Electronics.csv") }

function Test-Complete([string]$path) {
    if ($path.EndsWith(".gz")) {
        # đọc hết luồng gzip: tệp cụt sẽ ném lỗi
        try {
            $fs = [IO.File]::OpenRead($path)
            $gz = New-Object IO.Compression.GZipStream($fs, [IO.Compression.CompressionMode]::Decompress)
            $buf = New-Object byte[] 1048576
            while ($gz.Read($buf, 0, $buf.Length) -gt 0) { }
            return $true
        } catch { return $false } finally { if ($gz) { $gz.Dispose() }; if ($fs) { $fs.Dispose() } }
    }
    return (Get-Item $path).Length -gt 0
}

foreach ($f in $files) {
    $dst = Join-Path $raw $f[1]
    $part = "$dst.part"
    if (Test-Path $dst) {
        if (Test-Complete $dst) { Write-Host "Đã có và hợp lệ: $dst"; continue }
        Write-Host "Tệp $dst bị hỏng/cụt -> tải tiếp" -ForegroundColor Yellow
        Move-Item -Force $dst $part
    }
    for ($attempt = 1; $attempt -le 20; $attempt++) {
        Write-Host "Tải $($f[0]) (lần $attempt)"
        # -C - : tải tiếp từ cuối tệp .part ; --retry: tự thử lại khi rớt mạng
        curl.exe -L --fail -C - --retry 10 --retry-delay 5 --retry-all-errors --speed-limit 1000 --speed-time 60 -o $part $f[0]
        if ($LASTEXITCODE -eq 0) { break }
        if (Test-Complete $part) { break }   # tệp đã đủ (máy chủ trả 416 khi xin tải tiếp tệp đã đủ)
        Write-Host "curl lỗi $LASTEXITCODE -> thử lại sau 10 giây" -ForegroundColor Yellow
        Start-Sleep -Seconds 10
    }
    if (-not (Test-Complete $part)) { throw "Tải $($f[1]) chưa xong/không hợp lệ. Chạy lại .\download_data.ps1 để tải tiếp." }
    Move-Item -Force $part $dst
    Write-Host "Xong: $dst" -ForegroundColor Green
}
Get-ChildItem $raw | Format-Table Name, Length

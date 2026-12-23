# Chạy tự kiểm tra trong thư mục chỉ định, với PATH không có Python hay công cụ dựng.
param([Parameter(Mandatory)][string]$ThuMuc)
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
$env:PYTHONHOME = $null
$env:PYTHONPATH = $null
$bao = Join-Path $env:TEMP "kiem_tra_$PID.json"
$p = Start-Process (Join-Path $ThuMuc "SakaiStudio.exe") -PassThru -ArgumentList '--tu-kiem-tra', "`"$bao`""
$xong = $p.WaitForExit(600000)
if (Test-Path $bao) { Get-Content $bao -Encoding utf8 }
if (-not $xong) { $p.Kill(); throw "Quá thời gian chạy thử" }
if ($p.ExitCode) { throw "Chạy thử không đạt, mã $($p.ExitCode)" }

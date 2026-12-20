param(
    [int]$Port = 8000,
    [ValidateSet("auto", "cpu", "cuda")][string]$Device = "auto",
    [switch]$OpenBrowser,
    [switch]$Lan
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = "C:\Users\Ayaka\.conda\envs\Transunet\python.exe"
$CondaPillow = "C:\Users\Ayaka\.conda\pkgs\pillow-11.1.0-py310h096bfcc_0\Lib\site-packages"
$Required = @(
    $Python,
    $CondaPillow,
    (Join-Path $Root "models\ablation\pscf_fsag_seed11.pth"),
    (Join-Path $Root "data\new_flowers_70_15_15\annotations.json"),
    (Join-Path $Root "code\local_web.py"),
    (Join-Path $Root "code\local_web.html")
)
foreach ($Path in $Required) {
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "缺少本地运行依赖：$Path"
    }
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "$CondaPillow;$Root\code;$Root\runtime"
$Url = "http://127.0.0.1:$Port"
$Arguments = @((Join-Path $Root "code\local_web.py"), "--root", "$Root", "--port", "$Port", "--device", $Device)
if ($Lan) {
    $Arguments += "--lan"
    Write-Host "FPF-Net 局域网模式：允许同一 Wi-Fi 下的手机访问本机 IPv4 地址。"
}
Write-Host "FPF-Net 本地网页：$Url"

function Test-LocalService {
    try {
        $Health = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
        return $Health.ready -eq $true -and $Health.seed -eq 11 -and $Health.test_count -eq 134
    }
    catch {
        return $false
    }
}

if ($OpenBrowser) {
    try {
        if (Test-LocalService) {
            Start-Process $Url
            exit 0
        }

        $ServerProcess = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden -PassThru
        $Deadline = [DateTime]::UtcNow.AddSeconds(90)
        while ([DateTime]::UtcNow -lt $Deadline) {
            if ($ServerProcess.HasExited) {
                throw "本地服务启动失败，退出代码：$($ServerProcess.ExitCode)"
            }
            if (Test-LocalService) {
                Start-Process $Url
                Write-Host "FPF-Net 已启动并打开浏览器。"
                exit 0
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ServerProcess.HasExited) {
            Stop-Process -Id $ServerProcess.Id
        }
        throw "本地服务在 90 秒内未就绪，请检查 Python、模型权重和端口 $Port。"
    }
    catch {
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show(
            "FPF-Net 启动失败：`n$($_.Exception.Message)",
            "FPF-Net 本地识别",
            "OK",
            "Error"
        ) | Out-Null
        exit 1
    }
}

& $Python @Arguments

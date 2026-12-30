[CmdletBinding()]
param(
    [string]$Extras = "whisper,ocr,mcp",
    [switch]$NoMirror
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step([string]$msg) {
    Write-Host "[VideoKB] $msg" -ForegroundColor Cyan
}

function Write-WarnMsg([string]$msg) {
    Write-Host "[VideoKB] $msg" -ForegroundColor Yellow
}

function Write-ErrMsg([string]$msg) {
    Write-Host "[VideoKB] $msg" -ForegroundColor Red
}

Write-Step "VideoKB v1.0.0 Windows 安装引导"

$cleanExtras = ($Extras -replace "\s+", "").Trim(",")
if ($cleanExtras -eq "none" -or $cleanExtras -eq "core") {
    $cleanExtras = ""
}
$targetSpec = if ($cleanExtras) { ".[$cleanExtras]" } else { "." }

if (-not $NoMirror) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    Write-Step "已启用镜像加速: HF_ENDPOINT=$env:HF_ENDPOINT（传入 -NoMirror 可关闭）"
} else {
    Write-Step "已关闭 HF 镜像加速，将使用默认 Hugging Face 端点"
}

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $localUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $localUv) { return $localUv }
    $cargoUv = Join-Path $env:USERPROFILE ".cargo\bin\uv.exe"
    if (Test-Path $cargoUv) { return $cargoUv }
    return $null
}

function Find-CompatiblePython {
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $candidates += ,@("py", @("-3.12"))
        $candidates += ,@("py", @("-3.13"))
        $candidates += ,@("py", @("-3.11"))
        $candidates += ,@("py", @("-3"))
    }
    foreach ($name in @("python3.12", "python3.13", "python3.11", "python")) {
        if (Get-Command $name -ErrorAction SilentlyContinue) {
            $candidates += ,@($name, @())
        }
    }

    $sawUnsupported = $null
    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefix = $cand[1]
        try {
            $probe = & $exe @($prefix + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{sys.executable}')")) 2>$null
            if ($LASTEXITCODE -ne 0 -or -not $probe) { continue }
            $segs = $probe.Trim().Split("|", 2)
            $verStr = $segs[0]
            $pyExe = $segs[1]
            $parts = $verStr.Split(".")
            $maj = [int]$parts[0]
            $min = [int]$parts[1]
            if ($maj -eq 3 -and $min -ge 11 -and $min -le 13) {
                return @{ Executable = $pyExe; Version = $verStr }
            }
            if (-not $sawUnsupported) {
                $sawUnsupported = $verStr
            }
        } catch {
            continue
        }
    }
    return @{ Executable = $null; Version = $sawUnsupported }
}

function Invoke-UvVenv([string]$uvPath, [string]$pyArg) {
    & $uvPath venv --clear --python $pyArg .venv
    if ($LASTEXITCODE -eq 0) { return $true }
    Write-WarnMsg "uv venv 首次执行失败，尝试使用 --clear --link-mode=copy 重试..."
    & $uvPath venv --clear --link-mode=copy --python $pyArg .venv
    return ($LASTEXITCODE -eq 0)
}

function Invoke-UvInstall([string]$uvPath, [string]$pyPath, [string]$spec) {
    & $uvPath pip install --python $pyPath -e $spec
    if ($LASTEXITCODE -eq 0) { return $true }
    Write-WarnMsg "uv pip install 首次执行失败，尝试使用 --link-mode=copy 重试..."
    & $uvPath pip install --link-mode=copy --python $pyPath -e $spec
    return ($LASTEXITCODE -eq 0)
}

$uvExe = Find-Uv
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($uvExe) {
    Write-Step "检测到 uv: $uvExe"
    if (-not (Test-Path $venvPython)) {
        Write-Step "正在创建虚拟环境 .venv (Python 3.12)..."
        if (-not (Invoke-UvVenv $uvExe "3.12")) {
            Write-WarnMsg "uv 未直接命中本地 Python 3.12，尝试查找系统 Python (3.11-3.13)..."
            $pyInfo = Find-CompatiblePython
            if (-not $pyInfo.Executable) {
                if ($pyInfo.Version) {
                    Write-ErrMsg "检测到 Python $($pyInfo.Version)，当前仅支持 Python >=3.11,<3.14（Python 3.14+ 暂不被依赖轮子支持）。"
                } else {
                    Write-ErrMsg "未检测到兼容的 Python 3.11-3.13。"
                }
                Write-Host "请安装 Python 3.12，或执行: uv python install 3.12"
                exit 1
            }
            if (-not (Invoke-UvVenv $uvExe $pyInfo.Executable)) {
                Write-ErrMsg "使用 uv 创建 .venv 失败。"
                exit 1
            }
        }
    } else {
        Write-Step "复用已有虚拟环境 .venv"
    }

    Write-Step "正在安装 VideoKB ($targetSpec)..."
    if (-not (Invoke-UvInstall $uvExe $venvPython $targetSpec)) {
        Write-ErrMsg "依赖安装失败 (退出码 $LASTEXITCODE)。"
        exit 1
    }
} else {
    Write-WarnMsg "未检测到 uv，回退至系统 Python + venv 模式。"
    Write-Host '推荐先安装 uv 以获得极速安装体验: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    $pyInfo = Find-CompatiblePython
    if (-not $pyInfo.Executable) {
        if ($pyInfo.Version) {
            Write-ErrMsg "检测到 Python $($pyInfo.Version)，当前仅支持 Python >=3.11,<3.14（Python 3.14+ 暂不被依赖轮子支持）。"
        } else {
            Write-ErrMsg "系统 PATH 中未找到 Python 3.11-3.13。"
        }
        Write-Host "建议安装 uv (https://docs.astral.sh/uv/) 或安装 Python 3.12 (https://www.python.org/downloads/)。"
        exit 1
    }

    Write-Step "使用系统 Python $($pyInfo.Version): $($pyInfo.Executable)"
    if (-not (Test-Path $venvPython)) {
        Write-Step "正在创建虚拟环境 .venv..."
        & $pyInfo.Executable -m venv .venv
        if ($LASTEXITCODE -ne 0) {
            Write-ErrMsg "创建 .venv 失败。"
            exit 1
        }
    } else {
        Write-Step "复用已有虚拟环境 .venv"
    }

    Write-Step "正在升级 pip 并安装 VideoKB ($targetSpec)..."
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        Write-ErrMsg "pip 升级失败。"
        exit 1
    }
    & $venvPython -m pip install -e $targetSpec
    if ($LASTEXITCODE -ne 0) {
        Write-ErrMsg "依赖安装失败 (退出码 $LASTEXITCODE)。"
        exit 1
    }
}

Write-Host ""
Write-Step "安装完成！可使用以下命令启动 VideoKB："
Write-Host "  .\启动知识库.bat" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\videokb.exe serve" -ForegroundColor Green
Write-Host ""
Write-Host "可选配置: 复制 .env.example 为 .env 填写 OpenAI 兼容 / Ollama / 智谱密钥（留空亦可 Zero-Key 本地检索）。"

# PC (Windows): download Qwen3.5-2B at a pinned revision and convert the two B0 artifacts:
#   BF16 language decoder GGUF + F16 vision encoder/projector (mmproj) GGUF.
# Writes a tensor-type dump, SHA-256 and the exact conversion command next to each file.
# Must use the same llama.cpp commit as the Pi build (docs/decisions.md).
param(
    [string]$Python = "$env:USERPROFILE\anaconda3\envs\a2convert\python.exe",
    [string]$ModelRoot = "D:\EdgeLog_models",
    [string]$Revision = "15852e8c16360a2fea060d615a32b45270f8a8fc"
)
# Python tools log progress/INFO to stderr, which Windows PowerShell 5.1 treats as a terminating
# error under "Stop". Failures are detected through exit codes instead (Invoke-Checked).
$ErrorActionPreference = "Continue"

$Repo = Split-Path -Parent $PSScriptRoot
$Llama = Join-Path $Repo "third_party\llama.cpp"
$HfDir = Join-Path $ModelRoot "hf\Qwen3.5-2B"
$OutDir = Join-Path $ModelRoot "gguf"
New-Item -ItemType Directory -Force $HfDir, $OutDir | Out-Null

function Invoke-Checked([string]$Exe, [string[]]$ArgList) {
    & $Exe @ArgList 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE): $Exe $($ArgList -join ' ')" }
}

Write-Host "== Download Qwen/Qwen3.5-2B @ $Revision"
Invoke-Checked $Python @("-c", "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', revision='$Revision', local_dir=r'$HfDir')")

$Artifacts = @(
    @{ Name = "qwen3.5-2b-bf16.gguf";        Args = @("--outtype", "bf16") },
    @{ Name = "mmproj-qwen3.5-2b-f16.gguf";  Args = @("--mmproj", "--outtype", "f16") }
)
$Commit = (git -C $Llama rev-parse HEAD).Trim()

foreach ($a in $Artifacts) {
    $Out = Join-Path $OutDir $a.Name
    $ConvArgs = @("$Llama\convert_hf_to_gguf.py", $HfDir) + $a.Args + @("--outfile", $Out)
    Write-Host "== Convert $($a.Name)"
    Invoke-Checked $Python $ConvArgs
    "$Python $($ConvArgs -join ' ')`nllama.cpp commit: $Commit`nsource revision: $Revision" |
        Out-File -Encoding utf8 "$Out.convert.txt"

    Write-Host "== Dump tensor types for $($a.Name)"
    & $Python "$Llama\gguf-py\gguf\scripts\gguf_dump.py" --no-tensors $Out 2>$null | Out-File -Encoding utf8 "$Out.metadata.txt"
    if ($LASTEXITCODE -ne 0) { throw "gguf_dump failed for $Out" }
    & $Python "$Llama\gguf-py\gguf\scripts\gguf_dump.py" $Out 2>$null | Out-File -Encoding utf8 "$Out.dump.txt"
    if ($LASTEXITCODE -ne 0) { throw "gguf_dump failed for $Out" }

    $Hash = (Get-FileHash $Out -Algorithm SHA256).Hash.ToLower()
    "$Hash  $($a.Name)" | Out-File -Encoding ascii "$Out.sha256"
    Write-Host "$Hash  $($a.Name)  $((Get-Item $Out).Length) bytes"
}

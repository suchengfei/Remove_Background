param(
    [Parameter(Mandatory = $true)]
    [string]$BaseDir,
    [string]$Exe = "",
    [double]$PixelSize = 5.0,
    [UInt64]$MinComponentPixels = 5000,
    [switch]$SkipEvaluate
)

$ErrorActionPreference = "Stop"

$basePath = (Resolve-Path -LiteralPath $BaseDir).Path
if (-not $Exe) {
    $packageExe = Join-Path (Split-Path -Parent $PSScriptRoot) "bin\remove_background.exe"
    $buildExe = Join-Path $PSScriptRoot "build\remove_background.exe"
    if (Test-Path -LiteralPath $packageExe -PathType Leaf) {
        $Exe = $packageExe
    } elseif (Test-Path -LiteralPath $buildExe -PathType Leaf) {
        $Exe = $buildExe
    } else {
        throw "remove_background.exe was not found in bin or cpp/build"
    }
}
$exePath = (Resolve-Path -LiteralPath $Exe).Path
$runner = Join-Path $PSScriptRoot "run_sample.ps1"

$folders = Get-ChildItem -LiteralPath $basePath -Directory |
    Where-Object { $_.Name -match '^\d+$' } |
    Sort-Object { [int]$_.Name }

if (-not $folders) {
    throw "No numeric sample folders found below $basePath"
}

$passed = [System.Collections.Generic.List[string]]::new()
$failed = [System.Collections.Generic.List[string]]::new()

foreach ($folder in $folders) {
    $id = $folder.Name
    $cloud = Join-Path $folder.FullName "cloud_$id.pcd"
    $background = Join-Path $folder.FullName "background.pcd"
    if (-not (Test-Path -LiteralPath $cloud -PathType Leaf) -or
        -not (Test-Path -LiteralPath $background -PathType Leaf)) {
        Write-Warning "[$id] skipped: cloud/background PCD is missing"
        $failed.Add($id)
        continue
    }
    try {
        & $runner `
            -SampleDir $folder.FullName `
            -SampleId $id `
            -Exe $exePath `
            -PixelSize $PixelSize `
            -MinComponentPixels $MinComponentPixels `
            -SkipEvaluate:$SkipEvaluate
        $passed.Add($id)
    } catch {
        Write-Error "[$id] $($_.Exception.Message)" -ErrorAction Continue
        $failed.Add($id)
    }
}

Write-Host ""
Write-Host "All-sample run complete"
Write-Host "  passed: $($passed.Count) [$($passed -join ', ')]"
Write-Host "  failed: $($failed.Count) [$($failed -join ', ')]"

if ($failed.Count -gt 0) {
    exit 1
}

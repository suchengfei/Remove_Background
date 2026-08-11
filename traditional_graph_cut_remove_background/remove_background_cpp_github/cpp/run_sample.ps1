param(
    [Parameter(Mandatory = $true)]
    [string]$SampleDir,
    [string]$Exe = "",
    [string]$SampleId = "",
    [double]$PixelSize = 5.0,
    [UInt64]$MinComponentPixels = 5000,
    [string]$WorkpieceOutputDir = "",
    [switch]$SkipEvaluate
)

$ErrorActionPreference = "Stop"

$samplePath = (Resolve-Path -LiteralPath $SampleDir).Path
if (-not $SampleId) {
    $folderName = Split-Path -Leaf $samplePath
    if ($folderName -match '^\d+$') {
        $SampleId = $folderName
    } else {
        $cloudCandidates = @(Get-ChildItem -LiteralPath $samplePath `
            -Filter "cloud_*.pcd" -File)
        if ($cloudCandidates.Count -ne 1 -or
            $cloudCandidates[0].BaseName -notmatch '^cloud_(\d+)$') {
            throw "Cannot infer SampleId. Use -SampleId or keep exactly one cloud_N.pcd."
        }
        $SampleId = $matches[1]
    }
}
if ($SampleId -notmatch '^\d+$') {
    throw "SampleId must be numeric. Received: $SampleId"
}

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

$cloud = Join-Path $samplePath "cloud_$SampleId.pcd"
$background = Join-Path $samplePath "background.pcd"
$diffPrefix = Join-Path $samplePath "diff_$SampleId-c"
$diffNpy = "$diffPrefix.npy"
$diffPng = "$diffPrefix.png"
$final = Join-Path $samplePath "mask_diff_postprocessed_$SampleId-c.png"
$cleanMask = Join-Path $samplePath "mask_diff_postprocessed_$SampleId-c_clean.png"
$groundTruth = Join-Path $samplePath "refine_mask_diff_$SampleId.png"
if (-not $WorkpieceOutputDir) {
    $WorkpieceOutputDir = Join-Path $samplePath "workpieces"
}

foreach ($required in @($cloud, $background)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required input is missing: $required"
    }
}

Write-Host "[$SampleId] diff"
& $exePath diff `
    --cloud $cloud `
    --background $background `
    --output-prefix $diffPrefix `
    --pixel-size $PixelSize
if ($LASTEXITCODE -ne 0) { throw "diff failed for sample $SampleId" }

Write-Host "[$SampleId] optimized graph cut + intensity postprocess + repair"
& $exePath graph-cut `
    --input $diffPng `
    --output $final `
    --repair-cloud $cloud `
    --repair-background $background `
    --diff-npy $diffNpy `
    --pixel-size $PixelSize
if ($LASTEXITCODE -ne 0) { throw "optimized final graph cut failed for sample $SampleId" }

if (-not $SkipEvaluate -and (Test-Path -LiteralPath $groundTruth -PathType Leaf)) {
    Write-Host "[$SampleId] evaluate final mask"
    & $exePath evaluate --pred $final --gt $groundTruth
    if ($LASTEXITCODE -ne 0) { throw "evaluate failed for sample $SampleId" }
}

Write-Host "[$SampleId] clean mask"
& $exePath clean-mask `
    --input $final `
    --output $cleanMask `
    --min-component-pixels $MinComponentPixels
if ($LASTEXITCODE -ne 0) { throw "mask cleanup failed for sample $SampleId" }

Write-Host "[$SampleId] export total and split workpiece point clouds"
& $exePath split-workpieces `
    --cloud $cloud `
    --mask $cleanMask `
    --diff-npy $diffNpy `
    --output-dir $WorkpieceOutputDir `
    --pixel-size $PixelSize `
    --min-component-pixels $MinComponentPixels
if ($LASTEXITCODE -ne 0) { throw "workpiece export failed for sample $SampleId" }

foreach ($output in @($diffNpy, $diffPng, $final, $cleanMask, (Join-Path $WorkpieceOutputDir "workpiece_all.pcd"), (Join-Path $WorkpieceOutputDir "workpieces.json"))) {
    if (-not (Test-Path -LiteralPath $output -PathType Leaf)) {
        throw "Expected output was not created: $output"
    }
}

Write-Host "[$SampleId] complete"
Write-Host "  $diffNpy"
Write-Host "  $diffPng"
Write-Host "  $final"
Write-Host "  $cleanMask"
Write-Host "  $(Join-Path $WorkpieceOutputDir 'workpiece_all.pcd')"
Write-Host "  $(Join-Path $WorkpieceOutputDir 'workpieces.json')"

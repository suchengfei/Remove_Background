param(
    [string]$OutputRoot = "",
    [string]$Version = "",
    [switch]$SourceOnly
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $repoRoot "deliverables"
}
if (-not $Version) {
    $Version = Get-Date -Format "yyyyMMdd"
}

$outputRootFull = [System.IO.Path]::GetFullPath($OutputRoot)
$packageName = "remove_background_cpp_$Version"
$stage = Join-Path $outputRootFull $packageName
$zip = Join-Path $outputRootFull "$packageName.zip"

if (Test-Path -LiteralPath $stage) {
    throw "Package directory already exists: $stage"
}
if (Test-Path -LiteralPath $zip) {
    throw "Package archive already exists: $zip"
}

New-Item -ItemType Directory -Force -Path $stage | Out-Null

function Copy-TreeFiltered {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [string[]]$ExcludedDirectoryNames = @(),
        [string[]]$ExcludedExtensions = @(),
        [string[]]$ExcludedFileNames = @()
    )
    $sourceFull = [System.IO.Path]::GetFullPath($Source).TrimEnd('\')
    foreach ($file in Get-ChildItem -LiteralPath $sourceFull -Recurse -File) {
        $relative = $file.FullName.Substring($sourceFull.Length).TrimStart('\')
        $parts = $relative -split '\\'
        $directories = if ($parts.Count -gt 1) {
            $parts[0..($parts.Count - 2)]
        } else {
            @()
        }
        if ($directories | Where-Object { $ExcludedDirectoryNames -contains $_ }) {
            continue
        }
        if ($ExcludedExtensions -contains $file.Extension -or
            $ExcludedFileNames -contains $file.Name) {
            continue
        }
        $target = Join-Path $Destination $relative
        $targetParent = Split-Path -Parent $target
        New-Item -ItemType Directory -Force -Path $targetParent | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $target
    }
}

# C++ source, user scripts, tests, and vendored dependencies. Demo and
# validation point-cloud data are intentionally excluded from the delivery.
Copy-TreeFiltered `
    -Source (Join-Path $repoRoot "cpp") `
    -Destination (Join-Path $stage "cpp") `
    -ExcludedDirectoryNames @("build", "demo_output", "__pycache__", "artifacts", "examples") `
    -ExcludedExtensions @(".pyc", ".exe", ".dll", ".a", ".o", ".obj") `
    -ExcludedFileNames @("run_demo.ps1")

# The package documentation lives at the repository root in current releases;
# retain the legacy cpp/ location as a fallback for older source layouts.
$readmeSource = Join-Path $repoRoot "README.md"
$guideSource = Join-Path $repoRoot "USER_GUIDE.md"
if (-not (Test-Path -LiteralPath $readmeSource)) { $readmeSource = Join-Path $repoRoot "cpp\README.md" }
if (-not (Test-Path -LiteralPath $guideSource)) { $guideSource = Join-Path $repoRoot "cpp\USER_GUIDE.md" }
Copy-Item -LiteralPath $readmeSource -Destination (Join-Path $stage "README.md")
Copy-Item -LiteralPath $guideSource -Destination (Join-Path $stage "USER_GUIDE.md")

if (-not $SourceOnly) {
    $binDir = Join-Path $stage "bin"
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    foreach ($binary in @("remove_background.exe")) {
        $source = Join-Path $repoRoot "cpp\build\$binary"
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Prebuilt binary is missing: $source. Build the project first or use -SourceOnly."
        }
        Copy-Item -LiteralPath $source -Destination (Join-Path $binDir $binary)
    }
}

$buildInfo = @(
    "# Build and package information",
    "",
    "- Package: $packageName",
    "- Created: $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'))",
    "- C++ standard: C++17",
    "- Package mode: $(if ($SourceOnly) { 'source only' } else { 'source + Windows prebuilt binaries' })",
    '- Delivery scope: C++ engineering files only; no Python source, Python validation, or Python dependencies',
    '- User, demo, and validation point-cloud data: excluded',
    '- Entry document: `README.md`',
    '- Entry command: `powershell -NoProfile -ExecutionPolicy Bypass -File .\cpp\run_sample.ps1 -SampleDir D:\MyData\18`'
)
Set-Content -LiteralPath (Join-Path $stage "BUILD_INFO.md") `
    -Value $buildInfo -Encoding utf8

$manifestRows = foreach ($file in Get-ChildItem -LiteralPath $stage -Recurse -File |
                         Sort-Object FullName) {
    $relative = $file.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $relative"
}
Set-Content -LiteralPath (Join-Path $stage "MANIFEST.sha256") `
    -Value $manifestRows -Encoding ascii

Compress-Archive -LiteralPath $stage -DestinationPath $zip -CompressionLevel Optimal
$zipHash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$zip.sha256" `
    -Value "$zipHash  $packageName.zip" -Encoding ascii

$fileCount = (Get-ChildItem -LiteralPath $stage -Recurse -File).Count
$stageBytes = (Get-ChildItem -LiteralPath $stage -Recurse -File |
               Measure-Object Length -Sum).Sum
$zipBytes = (Get-Item -LiteralPath $zip).Length

Write-Host "Package created"
Write-Host "  directory: $stage"
Write-Host "  archive:   $zip"
Write-Host "  checksum:  $zip.sha256"
Write-Host "  files:     $fileCount"
Write-Host "  unpacked:  $([math]::Round($stageBytes / 1MB, 2)) MiB"
Write-Host "  zip:       $([math]::Round($zipBytes / 1MB, 2)) MiB"

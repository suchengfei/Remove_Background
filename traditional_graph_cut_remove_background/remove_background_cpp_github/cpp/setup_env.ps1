param(
    [switch]$Persist
)

$ErrorActionPreference = "Stop"

function Find-Executable([string]$Name, [string[]]$Roots) {
    $fromPath = Get-Command $Name -ErrorAction SilentlyContinue
    if ($fromPath) { return $fromPath.Source }
    foreach ($root in $Roots) {
        if (-not (Test-Path -LiteralPath $root)) { continue }
        $candidate = Get-ChildItem -LiteralPath $root -Recurse -Filter $Name -File -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($candidate) { return $candidate.FullName }
    }
    return $null
}

$cmake = Find-Executable "cmake.exe" @(
    "C:\Program Files\CMake\bin",
    "C:\Program Files (x86)\CMake\bin"
)
$winlibs = Get-ChildItem -LiteralPath "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" `
    -Directory -ErrorAction SilentlyContinue |
    Where-Object Name -Like "BrechtSanders.WinLibs*" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
$mingwBin = if ($winlibs) { Join-Path $winlibs.FullName "mingw64\bin" }
else { $null }
$gxx = Find-Executable "g++.exe" @($mingwBin)
$make = Find-Executable "mingw32-make.exe" @($mingwBin)
$ctest = if ($cmake) { Join-Path (Split-Path $cmake) "ctest.exe" } else { $null }

$missing = @()
if (-not $cmake) { $missing += "cmake.exe" }
if (-not $gxx) { $missing += "g++.exe" }
if (-not $make) { $missing += "mingw32-make.exe" }
if (-not $ctest -or -not (Test-Path -LiteralPath $ctest)) { $missing += "ctest.exe" }
if ($missing.Count) {
    throw "C++ environment is incomplete. Missing: $($missing -join ', ')"
}

$pathsToAdd = @((Split-Path $cmake), $mingwBin) | Where-Object { $_ }
$pathParts = $env:Path -split ';' | Where-Object { $_ }
$newPathParts = @($pathsToAdd) + @($pathParts)
$deduplicated = [System.Collections.Generic.List[string]]::new()
foreach ($part in $newPathParts) {
    if (-not ($deduplicated | Where-Object { $_.TrimEnd('\') -ieq $part.TrimEnd('\') })) {
        $deduplicated.Add($part)
    }
}
$env:Path = $deduplicated -join ';'

if ($Persist) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $userParts = @($userPath -split ';' | Where-Object { $_ })
    $persistParts = @($pathsToAdd) + $userParts
    $persistUnique = [System.Collections.Generic.List[string]]::new()
    foreach ($part in $persistParts) {
        if (-not ($persistUnique | Where-Object { $_.TrimEnd('\') -ieq $part.TrimEnd('\') })) {
            $persistUnique.Add($part)
        }
    }
    # Write the user variable explicitly. This is more reliable than the .NET
    # setter in restricted PowerShell hosts, where it may affect only the child
    # process environment.
    Set-ItemProperty -Path "HKCU:\Environment" -Name "Path" `
        -Value ($persistUnique -join ';') -Type ExpandString
    Write-Host "User PATH updated. Open a new terminal to inherit it."
}

Write-Host "CMake:         $cmake"
Write-Host "C++ compiler:  $gxx"
Write-Host "MinGW make:    $make"
Write-Host "CTest:         $ctest"
Write-Host "Current shell PATH updated."

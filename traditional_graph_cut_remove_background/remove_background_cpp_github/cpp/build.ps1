param(
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release",
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$buildDir = Join-Path $PSScriptRoot "build"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $setup = Join-Path $PSScriptRoot "setup_env.ps1"
    if (-not (Test-Path -LiteralPath $setup)) {
        throw "CMake was not found and setup_env.ps1 is missing."
    }
    . $setup
}

$configureArgs = @(
    "-S", $PSScriptRoot,
    "-B", $buildDir,
    "-DCMAKE_BUILD_TYPE=$Configuration"
)
if ((Get-Command g++ -ErrorAction SilentlyContinue) -and
    (Get-Command mingw32-make -ErrorAction SilentlyContinue)) {
    $configureArgs += @("-G", "MinGW Makefiles")
}

cmake @configureArgs
cmake --build $buildDir --config $Configuration --parallel

if ($RunTests) {
    ctest --test-dir $buildDir -C $Configuration --output-on-failure
}

Write-Host "Build complete: $buildDir"

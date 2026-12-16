<#
.SYNOPSIS
Zero-dependency MSVC C++20 AVX-512IFMA build script for SlotGraph (E1) Phase 1.
Builds build\slotgraph_ckks.dll and build\test_rns_ckks.exe using Visual Studio Build Tools.
#>
[CmdletBinding()]
param(
    [switch]$RunTests
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $Vcvars)) {
    throw "MSVC vcvars64.bat not found at $Vcvars"
}

$CommonFlags = '/nologo /O2 /arch:AVX512 /std:c++20 /EHsc /fp:precise /W3 /DNDEBUG'
$DllSrc = Join-Path $RepoRoot 'cpp\slotgraph_ckks_capi.cpp'
$DllNew = Join-Path $BuildDir 'slotgraph_ckks.new.dll'
$DllOut = Join-Path $BuildDir 'slotgraph_ckks.dll'
$DllObj = Join-Path $BuildDir 'slotgraph_ckks_capi.obj'

$TestSrc = Join-Path $RepoRoot 'cpp\test_rns_ckks.cpp'
$TestNew = Join-Path $BuildDir 'test_rns_ckks.new.exe'
$TestOut = Join-Path $BuildDir 'test_rns_ckks.exe'
$TestObj = Join-Path $BuildDir 'test_rns_ckks.obj'

Write-Output "[build] Compiling slotgraph_ckks.dll (MSVC /O2 /arch:AVX512 /std:c++20 /fp:precise)..."
cmd /c "`"$Vcvars`" >nul && cl $CommonFlags /LD `"$DllSrc`" /Fo:`"$DllObj`" /Fe:`"$DllNew`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Move-Item -Force $DllNew $DllOut

Write-Output "[build] Compiling test_rns_ckks.exe..."
cmd /c "`"$Vcvars`" >nul && cl $CommonFlags `"$TestSrc`" /Fo:`"$TestObj`" /Fe:`"$TestNew`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Move-Item -Force $TestNew $TestOut

Write-Output "[build] Built: $DllOut and $TestOut"

if ($RunTests) {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    Write-Output "[test] Running test_rns_ckks.exe (0 B GPU)..."
    & $TestOut
    exit $LASTEXITCODE
}

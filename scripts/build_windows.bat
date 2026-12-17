@echo off
setlocal enabledelayedexpansion

set "REPO_DIR=%~dp0.."
for %%I in ("%REPO_DIR%") do set "REPO_DIR=%%~fI"

REM 1. Locate Visual Studio / Build Tools (prefer VS 2017-2022 supported by CUDA 12.x)
set "VCVARS="
set "EXTRA_NVCC_FLAGS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -version [15.0^,18.0^) -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
    if not defined VCVARS (
        for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" (
                set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
                set "EXTRA_NVCC_FLAGS=-allow-unsupported-compiler"
            )
        )
    )
)
if not defined VCVARS (
    echo [ERROR] Could not find Visual Studio C++ Build Tools ^(vcvars64.bat^).
    echo         Install "Desktop development with C++" via Visual Studio Installer.
    exit /b 1
)
set "NVCC="
for /f "delims=" %%i in ('where nvcc 2^>nul') do if not defined NVCC set "NVCC=%%i"
if not defined NVCC if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
if not defined NVCC (
    for /d %%d in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*") do (
        if exist "%%d\bin\nvcc.exe" set "NVCC=%%d\bin\nvcc.exe"
    )
)
if not defined NVCC (
    echo [ERROR] Could not find nvcc.exe. Install CUDA Toolkit 12.x and ensure nvcc is on PATH.
    exit /b 1
)

echo [BUILD] MSVC : "%VCVARS%"
echo [BUILD] NVCC : "%NVCC%"
echo [BUILD] OUT  : "%REPO_DIR%\p100_kernels.dll"

call "%VCVARS%" >nul
"%NVCC%" -gencode arch=compute_60,code=sm_60 -O3 --use_fast_math -Wno-deprecated-gpu-targets %EXTRA_NVCC_FLAGS% -shared --cudart=shared ^
    -o "%REPO_DIR%\p100_kernels.dll" ^
    "%REPO_DIR%\src\p100_kernels.cu"
if errorlevel 1 (
    echo [ERROR] nvcc build failed.
    exit /b 1
)

del /q "%REPO_DIR%\p100_kernels.exp" "%REPO_DIR%\p100_kernels.lib" 2>nul
echo [OK] Built "%REPO_DIR%\p100_kernels.dll"

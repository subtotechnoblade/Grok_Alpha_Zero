@echo off
setlocal

set "MODEL=models\model_int8.onnx"
set "WORKERS=14"
set "K=8"
set "THREADS=1"
set "SIMS=2000"
set "DEVICE=--cpu"
set "HERE=%~dp0"
set "LOCAL=%LOCALAPPDATA%\GrokZeroLab"
set "PYDIR=%LOCAL%\python"
set "CODE=%LOCAL%\gomoku_code"
set "PATH=%PYDIR%;%PYDIR%\Library\bin;%PYDIR%\Scripts;%PATH%"

if not exist "%HERE%python_env.zip" (
    echo python_env.zip is missing from the shared folder.
    goto :fail
)
if not exist "%HERE%models\info.json" (
    echo models\ is missing from the shared folder. Run lab\make_lab_models.py at home.
    goto :fail
)

for %%A in ("%HERE%python_env.zip") do set "ZIPSTAMP=%%~zA %%~tA"
set "HAVE="
if exist "%PYDIR%\bundle.txt" set /p HAVE=<"%PYDIR%\bundle.txt"
if not "%HAVE%"=="%ZIPSTAMP%" (
    echo Unpacking Python onto this PC, only needed once per PC...
    rmdir /s /q "%PYDIR%" 2>nul
    mkdir "%PYDIR%"
    tar -xf "%HERE%python_env.zip" -C "%PYDIR%" || goto :fail
    echo %ZIPSTAMP%>"%PYDIR%\bundle.txt"
)

set "OVDIR=%LOCAL%\ov_pkgs"
if not exist "%HERE%ov_pkgs.zip" (
    echo ov_pkgs.zip is missing from the shared folder.
    goto :fail
)
for %%A in ("%HERE%ov_pkgs.zip") do set "OVSTAMP=%%~zA %%~tA"
set "HAVEOV="
if exist "%OVDIR%\bundle.txt" set /p HAVEOV=<"%OVDIR%\bundle.txt"
if not "%HAVEOV%"=="%OVSTAMP%" (
    echo Unpacking OpenVINO onto this PC, only needed once per PC...
    rmdir /s /q "%OVDIR%" 2>nul
    mkdir "%OVDIR%"
    tar -xf "%HERE%ov_pkgs.zip" -C "%OVDIR%" || goto :fail
    echo %OVSTAMP%>"%OVDIR%\bundle.txt"
)
set "PYTHONPATH=%OVDIR%"

echo Copying code onto this PC...
robocopy "%HERE%code" "%CODE%" /MIR /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :fail
cd /d "%CODE%"

echo === Grok Zero Gomoku lab worker on %COMPUTERNAME% ===
echo Starting self play. Press Ctrl+C once to stop; finished games are kept.
"%PYDIR%\python.exe" lab_worker.py --shared "%HERE%." --game Gomoku --model %MODEL% --generation 16 --workers %WORKERS% --k %K% --sims %SIMS% %DEVICE% --threads %THREADS% --openvino --per_worker
echo Worker exited.
pause
exit /b 0

:fail
echo Setup failed, see the message above. Nothing was written to the shared folder.
pause
exit /b 1

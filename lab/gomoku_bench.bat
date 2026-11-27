@echo off
setlocal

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

echo Copying code onto this PC...
robocopy "%HERE%code" "%CODE%" /MIR /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :fail
cd /d "%CODE%"

echo === Grok Zero Gomoku benchmark on %COMPUTERNAME% ===
"%PYDIR%\python.exe" bench.py --shared "%HERE%." || goto :fail
echo Benchmark finished, results are in the shared folder under bench\.
pause
exit /b 0

:fail
echo Setup failed, see the message above. Nothing was written to the shared folder.
pause
exit /b 1

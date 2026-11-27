@echo off
echo Hello from Grok Zero!
echo Computer: %COMPUTERNAME%    User: %USERNAME%
echo Running from: %~dp0

set "CHROME="
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe"

if defined CHROME (
    echo Opening Chrome: %CHROME%
    start "" "%CHROME%" "https://github.com"
) else (
    echo Chrome not found, opening the default browser instead
    start "" "https://github.com"
)

pause

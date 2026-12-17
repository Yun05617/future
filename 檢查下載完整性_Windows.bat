@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 scripts\verify_download.py
) else (
    python scripts\verify_download.py
)
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Check Python 3.12 and the extracted files above.
pause
exit /b %RESULT%

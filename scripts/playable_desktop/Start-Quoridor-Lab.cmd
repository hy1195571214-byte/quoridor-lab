@echo off
setlocal
where py >nul 2>nul
if errorlevel 1 goto try_python
py -3.12 -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
if errorlevel 1 goto try_python
py -3.12 "%~dp0launch.py" %*
goto finished

:try_python
where python >nul 2>nul
if errorlevel 1 goto missing
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
if errorlevel 1 goto missing
python "%~dp0launch.py" %*
goto finished

:missing
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/release/python-31210/
echo Enable the Python launcher or add Python to PATH during installation.
cmd /c exit 1

:finished
set "result=%errorlevel%"
if not "%result%"=="0" if not defined CI pause
exit /b %result%

@echo off
cd /d "%~dp0"
if not exist .venv\ready (
  echo Setting up Earlight. This happens once and takes a few minutes.
  py -3 -m venv .venv || python -m venv .venv || goto nopython
  .venv\Scripts\python -m pip install --quiet --disable-pip-version-check -e ".[claude]" || goto failed
  echo ok> .venv\ready
)
.venv\Scripts\python -m earlight --print %*
if errorlevel 1 pause
exit /b
:nopython
echo Python was not found. Install it from https://www.python.org/downloads/ and open this file again.
start https://www.python.org/downloads/
pause
exit /b 1
:failed
echo The setup did not finish. The lines above say why.
pause
exit /b 1

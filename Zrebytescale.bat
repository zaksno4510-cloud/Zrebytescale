@echo off
rem Zrebytescale: double-click to open the window. The first time, it prepares itself in .venv (needs the internet).
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "RUN=.venv\Scripts\python.exe"
if exist "%RUN%" goto ready

set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=python"
if not defined PY goto nopython
%PY% -c "print('\u521d\u56de\u30bb\u30c3\u30c8\u30a2\u30c3\u30d7\u3092\u5b9f\u884c\u3057\u3066\u3044\u307e\u3059\u3002\u6570\u5206\u304b\u304b\u308a\u307e\u3059\uff08\u6b21\u56de\u4ee5\u964d\u306f\u3059\u3050\u306b\u8d77\u52d5\u3057\u307e\u3059\uff09')"
%PY% -m venv .venv || goto failed

:ready
rem Install the parts it needs, also after this folder was replaced by another version. Without the internet, go on if the old parts still work.
"%RUN%" -c "import numpy, scipy, cv2, PIL, importlib.metadata as m, zrebytescale as z; raise SystemExit(m.version('zrebytescale') != z.__version__)" >nul 2>&1 && goto start
"%RUN%" -m pip install . && goto start
"%RUN%" -c "import numpy, scipy, cv2, PIL" >nul 2>&1 || goto failed

:start
"%RUN%" -m zrebytescale ui
if errorlevel 1 pause
exit /b

:nopython
echo Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ and open this file again.
pause
exit /b 1

:failed
echo Could not get ready. See the message above.
pause
exit /b 1

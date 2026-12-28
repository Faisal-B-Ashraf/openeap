@echo off
rem Double-click this file to start OpenEAP. The first time it also fetches the packages that OpenEAP needs.
rem In a command window it takes the words of the command "openeap" too, for example:  "Start OpenEAP.bat" selftest
setlocal
title OpenEAP
pushd "%~dp0"
if not exist "src\openeap\starter.py" goto zipped

rem Python 3.10 to 3.14, the 64-bit one: for a newer one some packages are not made yet
set "FIT=import sys,venv,ensurepip;sys.exit(not((3,10)<=sys.version_info[:2]<=(3,14) and sys.maxsize>2**32))"
set PY=
for %%V in (3.14 3.13 3.12 3.11 3.10) do if not defined PY call :try py -%%V
if not defined PY call :try "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY call :try python
if defined PY goto start

echo.
echo OpenEAP needs Python, a free program, in a version from 3.10 to 3.14. This computer does not have one.
where winget >nul 2>nul
if errorlevel 1 goto byhand
echo Windows can fetch it from python.org for you. It goes into your own user folder.
choice /c YN /n /m "Install Python 3.14 now? [Y/N] "
if errorlevel 2 goto byhand
winget install --exact --id Python.Python.3.14 --source winget --scope user
call :try "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY call :try py -3.14
if defined PY goto start
echo.
echo That did not work.

:byhand
echo.
echo 1. Open  https://www.python.org/downloads/windows/
echo 2. Under "Stable Releases" take the first Python 3.14, "Windows installer (64-bit)", and run it.
echo    Not 3.15 or newer: some of the packages that OpenEAP needs are not made for it yet.
echo 3. Start this file again.
echo.
pause
popd
exit /b 1

:start
%PY% -I "src\openeap\starter.py" %*
set "CODE=%ERRORLEVEL%"
if "%~1"=="" if not "%CODE%"=="0" pause
popd
exit /b %CODE%

:zipped
echo.
echo The other files of OpenEAP are not beside this one. If you opened it inside the ZIP file:
echo right-click the ZIP file, choose "Extract All", and start this file in the new folder.
echo.
pause
popd
exit /b 1

:try
%* -c "%FIT%" >nul 2>nul
if not errorlevel 1 set PY=%*
exit /b 0

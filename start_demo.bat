@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Fall Detection Demo

rem 依次尝试: 项目内虚拟环境 -> FALL_PYTHON 环境变量 -> .python_path 本地配置
rem -> PATH 中的 python -> py 启动器
rem 说明: .python_path 是单行解释器路径, 已被 .gitignore 忽略, 只存在于本机,
rem       因此仓库里不会出现任何个人目录。
set "PY="
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"
if not defined PY if exist "venv\Scripts\python.exe" set PY="venv\Scripts\python.exe"
if not defined PY if defined FALL_PYTHON if exist "%FALL_PYTHON%" set PY="%FALL_PYTHON%"
if not defined PY if exist ".python_path" set /p PY=<".python_path"
rem 以 .exe 结尾且未加引号时补上引号, 避免路径含空格导致命令被拆开
if defined PY if /i "%PY:~-4%"==".exe" set PY="%PY%"
if not defined PY (
  where python >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 set "PY=py -3"
)

if not defined PY (
  echo   [错误] 没找到可用的 Python 解释器。请任选一种方式:
  echo          1) 在项目目录执行: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
  echo          2) 设置环境变量 FALL_PYTHON 指向已装好依赖的解释器
  echo          3) 在项目根目录新建 .python_path, 写入一行解释器完整路径
  pause
  exit /b 1
)

echo ============================================
echo   Fall Detection Demo  /  跌倒检测演示台
echo ============================================
echo   Python : %PY%
echo   地址   : http://127.0.0.1:8765/demo.html
echo   新视频可直接拖进页面自动识别
echo   关闭本窗口即停止服务
echo ============================================

netstat -ano | findstr ":8765" | findstr "LISTENING" >nul
if %errorlevel%==0 (
  echo   端口 8765 已有服务在运行，直接打开页面。
) else (
  start "" /b %PY% app.py 8765
  timeout /t 2 /nobreak >nul
)
start "" http://127.0.0.1:8765/demo.html

echo.
echo   已打开浏览器。按任意键停止服务并退出...
pause >nul
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765" ^| findstr "LISTENING"') do taskkill /f /pid %%a >nul 2>&1
exit

@echo off
chcp 65001 >nul
REM 美股多维分析终端 - Windows 启动脚本
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 python，请先安装 Python 3.10 或更高版本
    echo 下载地址: https://www.python.org/downloads/
    echo 安装时请勾选 "Add python.exe to PATH"
    pause
    exit /b 1
)

REM 检查 Python 版本 >= 3.10
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
    echo [错误] Python 版本过低，需要 3.10 或更高版本
    python --version
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo 首次运行，创建虚拟环境...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
    echo 安装依赖，请稍候...
    ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络连接
        pause
        exit /b 1
    )
    echo 依赖安装完成。
)

echo 启动中，浏览器将自动打开 http://127.0.0.1:8770
".venv\Scripts\python.exe" -m backend.main
pause

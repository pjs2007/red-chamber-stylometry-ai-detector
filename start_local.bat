@echo off
chcp 65001 >nul
echo ============================================================
echo   红楼梦多尺度文风断层盲测与 AI 仿写检测系统 - 本地一键启动
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/2] 正在后台启动 FastAPI 推理与日志服务 (http://127.0.0.1:8000) ...
start "HLM-FastAPI-Backend" cmd /k "python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo [2/2] 正在启动 Streamlit 可视化交互界面 (http://localhost:8501) ...
python -m streamlit run frontend/app.py --server.port 8501
pause

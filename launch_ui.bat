@echo off
echo ========================================
echo Ramcharitmanas RAG + LoRA System UI
echo ========================================
echo.
echo Choose version:
echo.
echo 1. FAST Demo (Instant - RAG only)
echo 2. Full Version (Slower - RAG + LoRA AI)
echo.
set /p choice="Enter choice (1 or 2): "
echo.

call venv\Scripts\activate.bat

if "%choice%"=="1" (
    echo Starting FAST demo...
    echo Opens at: http://127.0.0.1:7861
    python app_fast.py
) else (
    echo Starting full version...
    echo Opens at: http://127.0.0.1:7860
    echo First query takes ~30 seconds to load model
    python app.py
)

pause

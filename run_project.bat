@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo Could not create the virtual environment. Install Python 3.11 or newer.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example.
    echo Add at least one model API key, save the file, then run this script again.
    start "" notepad.exe "%CD%\.env"
    pause
    exit /b 0
)

echo Installing or updating project dependencies...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r backend\requirements.txt
if errorlevel 1 (
    echo Backend dependency installation failed.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r frontend\requirements.txt
if errorlevel 1 (
    echo Frontend dependency installation failed.
    pause
    exit /b 1
)

echo Starting FastAPI and Streamlit...
start "RAG Backend" "%CD%\.venv\Scripts\python.exe" -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
start "RAG Frontend" "%CD%\.venv\Scripts\python.exe" -m streamlit run frontend\app.py --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
echo Backend: http://127.0.0.1:8000
echo UI:      http://127.0.0.1:8501
echo Keep both terminal windows open while using the app.
endlocal

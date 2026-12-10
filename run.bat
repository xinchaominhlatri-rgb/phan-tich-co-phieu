@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Dang cai dat lan dau, vui long doi...
  python -m venv .venv || (echo Can cai Python 3.10+ tu https://www.python.org & pause & exit /b 1)
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
.venv\Scripts\python.exe -m streamlit run app.py --browser.gatherUsageStats false

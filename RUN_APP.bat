@echo off
title AI Trading Intelligence
cd /d "%~dp0"
if not exist ".venv" (
    echo Membuat virtual environment...
    py -m venv .venv
)
call .venv\Scripts\activate.bat
echo Memasang atau memperbarui library...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Menjalankan AI Trading Intelligence...
python -m streamlit run app.py
pause

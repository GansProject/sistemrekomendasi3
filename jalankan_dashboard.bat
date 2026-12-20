@echo off
title Dashboard Musik Indonesia
cd /d "%~dp0"
echo Menjalankan dashboard... browser akan terbuka otomatis.
echo Tutup jendela ini untuk menghentikan dashboard.
python -m streamlit run dashboard_simple.py
pause

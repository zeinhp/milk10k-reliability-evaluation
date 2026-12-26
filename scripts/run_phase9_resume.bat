@echo off
REM Phase 9 resume: seeds 1,3 on GPU0 (GPU1 run stalled). Resume-safe.
cd /d "%~dp0..\src"
call ..\venv\Scripts\activate.bat
python stress_test_perlesion.py --device cuda:0 --seeds 1,3 --csv_suffix _gpu1 > ..\outputs\logs\stress_perlesion_resume.log 2>&1
echo Selesai.
pause

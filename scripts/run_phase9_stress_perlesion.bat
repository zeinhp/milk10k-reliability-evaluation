@echo off
REM Phase 9: per-lesion stress-test inference (A1 + Full only), read-only. Run once; resume-safe.
REM Two GPUs in parallel (seeds split like the original stress-test runs).
cd /d "%~dp0..\src"
call ..\venv\Scripts\activate.bat
if not exist "..\outputs\logs" mkdir "..\outputs\logs"
start "gpu1" cmd /c "python stress_test_perlesion.py --device cuda:1 --seeds 1,3 --csv_suffix _gpu1 > ..\outputs\logs\stress_perlesion_gpu1.log 2>&1"
python stress_test_perlesion.py --device cuda:0 --seeds 0,2,4 --csv_suffix _gpu0 > ..\outputs\logs\stress_perlesion_gpu0.log 2>&1
echo Selesai. Tunggu jendela gpu1 juga selesai, lalu lanjutkan.
pause

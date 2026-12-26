@echo off
REM Phase 14 (frozen protocol). GPU0: seeds 0,2,4; GPU1 window: seeds 1,3. Resume-safe.
cd /d "%~dp0..\src"
call ..\venv\Scripts\activate.bat
start "p14_gpu1" cmd /c "%~dp0run_phase14_gpu1.bat"
python phase14_infer.py --task a --device cuda:0 --seeds 0,2,4 --csv_suffix _gpu0 > ..\outputs\logs\p14a_gpu0.log 2>&1
python phase14_infer.py --task b --device cuda:0 --seeds 0,2,4 --csv_suffix _gpu0 > ..\outputs\logs\p14b_gpu0.log 2>&1
python save_risk_scores.py --device cuda:0 --seeds 0,2,4 --split val --csv_suffix _val_gpu0 > ..\outputs\logs\p14c_gpu0.log 2>&1
echo GPU0 selesai. Tunggu jendela GPU1 juga selesai.
pause

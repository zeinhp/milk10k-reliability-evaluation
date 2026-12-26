@echo off
REM Phase 14 GPU1 part: seeds 1,3 (14a, 14b, 14c validation risk scores). Resume-safe.
cd /d "%~dp0..\src"
call ..\venv\Scripts\activate.bat
python phase14_infer.py --task a --device cuda:1 --seeds 1,3 --csv_suffix _gpu1 > ..\outputs\logs\p14a_gpu1.log 2>&1
python phase14_infer.py --task b --device cuda:1 --seeds 1,3 --csv_suffix _gpu1 > ..\outputs\logs\p14b_gpu1.log 2>&1
python save_risk_scores.py --device cuda:1 --seeds 1,3 --split val --csv_suffix _val_gpu1 > ..\outputs\logs\p14c_gpu1.log 2>&1
echo GPU1 selesai.
pause

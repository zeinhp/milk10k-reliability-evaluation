@echo off
REM Phase 14 GPU0 resume part: seeds 1,3 (14a, 14b, 14c validation risk scores). Resume-safe.
cd /d "%~dp0..\src"
call ..\venv\Scripts\activate.bat
python phase14_infer.py --task a --device cuda:0 --seeds 1,3 --csv_suffix _g0b > ..\outputs\logs\p14a_g0b.log 2>&1
python phase14_infer.py --task b --device cuda:0 --seeds 1,3 --csv_suffix _g0b > ..\outputs\logs\p14b_g0b.log 2>&1
python save_risk_scores.py --device cuda:0 --seeds 1,3 --split val --csv_suffix _val_g0b > ..\outputs\logs\p14c_g0b.log 2>&1
echo GPU0 resume selesai.
pause

@echo off
title CommentLens
setlocal
cd /d "%~dp0" || goto :error
set "VARIANT="
set "PYTHONUTF8=1"
set "MKL_NUM_THREADS=3"
set "OMP_NUM_THREADS=3"
set "STREAMLIT_SERVER_SHOW_EMAIL_PROMPT=false"
set "URL=http://127.0.0.1:8502"
set "PY=venv\Scripts\python.exe"
for %%F in (models\final\svm_toxic.joblib models\final\toxic_bilstm.pt models\final\svm_spam.joblib models\final\spam_bilstm.pt models\final\ensemble_spam.json models_social\final\svm_toxic.joblib models_social\final\toxic_bilstm.pt models_social\final\ensemble_toxic.json) do (
    if not exist "%%F" (
        echo Thieu tep %%F
        goto :models
    )
)
if exist "%PY%" goto :check
echo Can Python 3.12 va Internet cho lan cai dau tien.
py -3.12 -m venv venv || goto :error
:check
"%PY%" -c "import sys,urllib.request as r;sys.exit(r.urlopen('%URL%/_stcore/health',timeout=2).read().strip()!=b'ok')" >nul 2>&1
if not errorlevel 1 (
    start "" "%URL%"
    exit /b 0
)
"%PY%" -c "import torch,sklearn,pandas,streamlit,joblib,pyarrow" >nul 2>&1
if not errorlevel 1 goto :serve
"%PY%" -m pip install -r requirements-demo.txt || goto :error
:serve
echo Giu cua so nay khi trinh chieu. Nhan Ctrl+C de dung may chu.
"%PY%" -m streamlit run src/app.py --server.address 127.0.0.1 --server.port 8502 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false --server.headless false
if not errorlevel 1 exit /b 0
goto :error
:models
echo Thieu trong so. Giai nen day du goi demo hoac xem README.md.
pause
exit /b 1
:error
echo Kiem tra Python 3.12, thu muc da giai nen va ket noi Internet neu can cai thu vien.
pause
exit /b 1

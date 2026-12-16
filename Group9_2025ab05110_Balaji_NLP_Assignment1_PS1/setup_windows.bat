@echo off
REM One-time setup on Windows with Anaconda/Miniconda. Run from "Anaconda Prompt" inside this folder.
call conda create -n nlpqa python=3.10 -y || goto :error
call conda activate nlpqa || goto :error
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error
python -m pip install -r requirements.txt || goto :error
python -m ipykernel install --user --name nlpqa --display-name "Python (nlpqa)" || goto :error
python -c "import torch, faiss, transformers, sentence_transformers; print('OK torch', torch.__version__)" || goto :error
echo.
echo Setup complete. Start Jupyter with:  conda activate nlpqa ^&^& jupyter notebook
echo Then open notebook\Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb and choose the kernel "Python (nlpqa)".
goto :eof
:error
echo Setup failed - see the message above.
exit /b 1

# Setup

Python 3.12 with a CUDA build of PyTorch. The commands below are for Windows PowerShell, run from `eksperimen/lokal`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX   # match the CUDA version from nvidia-smi
pip install -r requirements-lokal.txt
```

`python -c "import torch; print(torch.cuda.is_available())"` should print `True`. The exact package versions of the reference run are in `../hasil/pip_freeze.txt`.

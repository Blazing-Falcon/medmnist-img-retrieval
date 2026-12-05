# Setup

Python 3.12. Run from `dashboard/`.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python skrip/unduh_bobot.py                       # DINOv2, BiomedCLIP and DenseNet121 weights into db/bobot
export RISET_DIR=/path/to/medmnist-retrieval      # root of a clone of this repo, with features extracted
python -m bangun_db.bangun                        # builds db/ (once)
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Building db/

`RISET_DIR` points to the root of the research repo. The build uses the features in `eksperimen/lokal` when present, otherwise those in `eksperimen/lengkap`. Those features are not in git, so the notebooks have to be run first.

| Option | Effect |
| --- | --- |
| `--subset pathmnist` | build one subset only |
| `--hitung-ulang` | recompute the numbers from existing top-k files, without features |
| `--paksa` | overwrite existing files |
| `--manifest` | rewrite `db/manifest.json` only |

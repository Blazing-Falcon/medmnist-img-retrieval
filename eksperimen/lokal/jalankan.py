# Runs the notebooks in order and saves them with their outputs. Progress is appended to kerja/progres.log.
# usage examples (from this folder, with the virtual environment active):
#   python jalankan.py --batas 64                          smoke test, both subsets, all scenarios
#   python jalankan.py --subsets bloodmnist --skenario s1  timing run
#   python jalankan.py                                     full run (finished parts are skipped)
#   python jalankan.py --mulai 05                          start from notebook 05
import os, sys, glob, time, argparse, asyncio

ap = argparse.ArgumentParser()
ap.add_argument('--subsets', default='bloodmnist,pathmnist')
ap.add_argument('--skenario', default='s1,s2,s3')
ap.add_argument('--batas', type=int, default=0, help='>0: only the first N images per split (smoke test)')
ap.add_argument('--bs', type=int, default=64, help='GPU batch size')
ap.add_argument('--mulai', default='00', help='first notebook number to run')
ap.add_argument('--sampai', default='07', help='last notebook number to run')
ap.add_argument('--keluaran', default='', help='folder for the executed notebooks (default: this folder, or kerja/ for smoke tests)')
a = ap.parse_args()

os.environ.update(MEDRET_SUBSETS=a.subsets, MEDRET_SKENARIO=a.skenario, MEDRET_BATAS=str(a.batas), MEDRET_BS=str(a.bs),
                  HF_HUB_DISABLE_SYMLINKS_WARNING='1', PYTHONIOENCODING='utf-8')
if sys.platform == 'win32':
    try:  # zmq (used by the Jupyter kernel) needs the selector event loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except AttributeError:
        pass

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

LOKAL = os.path.dirname(os.path.abspath(__file__))
KERJA = os.environ.get('MEDRET_KERJA', os.path.join(LOKAL, 'kerja'))
os.makedirs(KERJA, exist_ok=True)
LOG = os.path.join(KERJA, 'progres.log')
# smoke-test notebooks go to kerja/ so they do not overwrite the committed, fully executed notebooks
OUT = a.keluaran or (os.path.join(KERJA, f'notebook_uji{a.batas}') if a.batas else LOKAL)
os.makedirs(OUT, exist_ok=True)


def log(msg):
    msg = time.strftime('%H:%M:%S ') + msg
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


nbs = [p for p in sorted(glob.glob(os.path.join(LOKAL, '[0-9][0-9]_*.ipynb'))) if a.mulai <= os.path.basename(p)[:2] <= a.sampai]
log(f'== mulai: subsets={a.subsets} skenario={a.skenario} batas={a.batas} notebook={[os.path.basename(p) for p in nbs]}')
for p in nbs:
    name, t0 = os.path.basename(p), time.time()
    log(f'>> {name}')
    nb = nbformat.read(p, as_version=4)
    try:
        ExecutePreprocessor(timeout=None, kernel_name='python3').preprocess(nb, {'metadata': {'path': LOKAL}})
    except Exception as e:
        nbformat.write(nb, os.path.join(OUT, name))
        log(f'!! GAGAL di {name} setelah {time.time() - t0:.0f}s: {type(e).__name__}. Lihat output sel terakhir di {os.path.join(OUT, name)}')
        sys.exit(1)
    nbformat.write(nb, os.path.join(OUT, name))
    log(f'<< {name} selesai dalam {(time.time() - t0) / 60:.1f} menit')
log('== semua notebook selesai')

"""Unduh bobot DINOv2, BiomedCLIP, dan DenseNet121 ke DASH_BOBOT.

Jalankan dari akar repo: python dashboard/skrip/unduh_bobot.py
Semua berkas mendarat di subfolder $DASH_BOBOT (bawaan dashboard/db/bobot) sehingga
bobot ikut berpindah bersama basis data. Berkas yang sudah ada dilewati.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from dashboard.app.inferensi import (  # noqa: E402
    BobotTidakAda,
    bobot_ada,
    direktori_bobot,
    fitur_untuk,
    muat_semua,
)

REPO_DINOV2 = 'timm/vit_small_patch14_dinov2.lvd142m'
REPO_BIOMEDCLIP = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
URL_DENSENET = 'https://download.pytorch.org/models/densenet121-a639ec97.pth'
BERKAS_DENSENET = 'densenet121-a639ec97.pth'


def _mb(jalur) -> str:
    return f'{os.path.getsize(jalur) / 1e6:.1f} MB'


def _unduh_hf(repo: str, nama: str) -> int:
    from huggingface_hub import hf_hub_download

    try:
        jalur = hf_hub_download(repo, nama, local_files_only=True)
    except Exception:
        print(f'  mengunduh {nama} ...', flush=True)
        jalur = hf_hub_download(repo, nama)
        print(f'  {nama}: {_mb(jalur)}')
        return os.path.getsize(jalur)
    print(f'  {nama}: sudah ada ({_mb(jalur)}), dilewati')
    return 0


def _unduh_densenet(bobot: Path) -> int:
    tujuan = bobot / 'torch' / 'hub' / 'checkpoints'
    berkas = tujuan / BERKAS_DENSENET
    if berkas.is_file():
        print(f'  {BERKAS_DENSENET}: sudah ada ({_mb(berkas)}), dilewati')
        return 0

    import torch

    tujuan.mkdir(parents=True, exist_ok=True)
    print(f'  mengunduh {BERKAS_DENSENET} ...', flush=True)
    torch.hub.load_state_dict_from_url(URL_DENSENET, model_dir=str(tujuan), map_location='cpu')
    print(f'  {BERKAS_DENSENET}: {_mb(berkas)}')
    return os.path.getsize(berkas)


def main() -> int:
    bobot = direktori_bobot()
    bobot.mkdir(parents=True, exist_ok=True)
    os.environ['DASH_BOBOT'] = str(bobot)
    os.environ['HF_HOME'] = str(bobot / 'hf')
    os.environ['TORCH_HOME'] = str(bobot / 'torch')

    print(f'Tujuan bobot: {bobot}')
    print('DINOv2 (timm, HF hub):')
    total = _unduh_hf(REPO_DINOV2, 'model.safetensors')
    print('BiomedCLIP (open_clip, HF hub):')
    total += _unduh_hf(REPO_BIOMEDCLIP, 'open_clip_config.json')
    total += _unduh_hf(REPO_BIOMEDCLIP, 'open_clip_pytorch_model.bin')
    print('DenseNet121 (torchvision):')
    total += _unduh_densenet(bobot)

    print(f'Total diunduh: {total / 1e6:.1f} MB')
    print(f'Status bobot: {bobot_ada()}')

    print('Memeriksa pemuatan model ...', flush=True)
    muat_semua('bloodmnist')
    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fitur = fitur_untuk('bloodmnist', np.zeros((224, 224, 3), dtype=np.uint8))

    print('OK, semua model termuat dan dapat menghitung fitur.')
    for nama in ('dinov2', 'biomedclip', 'densenet121'):
        print(f'  {nama}: norma {float(np.linalg.norm(fitur[nama])):.4f}, dimensi {fitur[nama].shape[0]}')
    print(f"  klasik: dimensi {fitur['klasik'].shape[0]}, hsv: dimensi {fitur['hsv'].shape[0]}")
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except BobotTidakAda as salah:
        print(f'GAGAL: {salah}', file=sys.stderr)
        sys.exit(1)

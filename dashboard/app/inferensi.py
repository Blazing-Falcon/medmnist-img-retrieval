"""Fitur gambar untuk dashboard: dekode unggahan, siapkan gambar, dan ekstraksi fitur.

Torch, OpenCV, dan scikit-image sengaja diimpor di dalam fungsi. Halaman yang hanya
menampilkan angka dari basis data tidak membayar biaya impor torch sama sekali;
model baru dimuat saat unggahan pertama (kecuali DASH_PRELOAD=1 memanggil
``muat_semua`` saat aplikasi mulai).
"""
from __future__ import annotations

import gc
import glob
import io
import json
import os
import threading
import warnings
from pathlib import Path

import numpy as np

SUBSET_UKURAN = {'bloodmnist': 224, 'pathmnist': 128}

_UKURAN_MASUK = 224
_BATAS_PIKSEL = 40_000_000
_FORMAT_DIIZINKAN = {'PNG', 'JPEG', 'WEBP', 'BMP', 'TIFF'}
_NAMA_MODEL = ('dinov2', 'biomedclip', 'densenet121')
_BERKAS_DENSENET = 'densenet121-a639ec97.pth'
_REPO_DINOV2 = 'timm/vit_small_patch14_dinov2.lvd142m'
_REPO_BIOMEDCLIP = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'

_RATA_IMAGENET = (0.485, 0.456, 0.406)
_SIMPANGAN_IMAGENET = (0.229, 0.224, 0.225)

_BAGIAN_KLASIK = {'Warna HSV': slice(0, 128), 'LBP': slice(128, 156), 'GLCM': slice(156, 174)}

_KUNCI = threading.Lock()
_MODEL: dict[str, dict] = {}


class GambarDitolak(Exception):
    """Unggahan tidak dapat dipakai; pesannya pendek dan siap ditampilkan."""


class BobotTidakAda(Exception):
    """Bobot model belum diunduh ke DASH_BOBOT."""


# ------------------------------------------------------------------ bobot dan lingkungan

def direktori_bobot() -> Path:
    """Folder bobot: DASH_BOBOT, atau dashboard/db/bobot bila tidak diset."""
    mentah = os.environ.get('DASH_BOBOT')
    if mentah:
        return Path(mentah).expanduser().resolve()
    return (Path(__file__).resolve().parents[1] / 'db' / 'bobot').resolve()


def _snapshot(repo: str, nama_berkas: str) -> Path | None:
    folder = direktori_bobot() / 'hf' / 'hub' / f'models--{repo.replace("/", "--")}'
    pola = str(folder / 'snapshots' / '*' / nama_berkas)
    for kandidat in sorted(glob.glob(pola), reverse=True):
        if os.path.isfile(kandidat):
            return Path(kandidat)
    return None


def _berkas_model(nama: str) -> Path | None:
    if nama == 'dinov2':
        return _snapshot(_REPO_DINOV2, 'model.safetensors')
    if nama == 'biomedclip':
        if _snapshot(_REPO_BIOMEDCLIP, 'open_clip_config.json') is None:
            return None
        return _snapshot(_REPO_BIOMEDCLIP, 'open_clip_pytorch_model.bin')
    if nama == 'densenet121':
        berkas = direktori_bobot() / 'torch' / 'hub' / 'checkpoints' / _BERKAS_DENSENET
        return berkas if berkas.is_file() else None
    raise ValueError(f'nama model tidak dikenal: {nama}')


def bobot_ada() -> dict[str, bool]:
    return {nama: _berkas_model(nama) is not None for nama in _NAMA_MODEL}


def _siapkan_lingkungan() -> None:
    """Arahkan cache timm/open_clip/torchvision ke subfolder DASH_BOBOT."""
    bobot = direktori_bobot()
    os.environ['DASH_BOBOT'] = str(bobot)
    os.environ['HF_HOME'] = str(bobot / 'hf')
    os.environ['TORCH_HOME'] = str(bobot / 'torch')
    if all(bobot_ada().values()):
        os.environ.setdefault('HF_HUB_OFFLINE', '1')


def _normalisasi(rata, simpangan):
    import torch
    mean = torch.tensor(rata, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(simpangan, dtype=torch.float32).view(1, 3, 1, 1)
    return mean, std


# ------------------------------------------------------------------ pemuatan model

def _muat_dinov2() -> dict:
    if _berkas_model('dinov2') is None:
        raise BobotTidakAda('bobot dinov2 belum tersedia di server ini')
    _siapkan_lingkungan()
    import timm

    model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True,
                              img_size=_UKURAN_MASUK, num_classes=0)
    model.eval()
    mean, std = _normalisasi(_RATA_IMAGENET, _SIMPANGAN_IMAGENET)
    return {'model': model, 'mean': mean, 'std': std}


def _muat_biomedclip() -> dict:
    berkas = _berkas_model('biomedclip')
    konfig = _snapshot(_REPO_BIOMEDCLIP, 'open_clip_config.json')
    if berkas is None or konfig is None:
        raise BobotTidakAda('bobot biomedclip belum tersedia di server ini')
    _siapkan_lingkungan()
    import open_clip
    from open_clip.model import CLIP, CLIPTextCfg, CLIPVisionCfg

    isi = json.loads(konfig.read_text(encoding='utf-8'))
    mc = isi['model_cfg']
    # Venv ini tidak punya transformers, jadi menara teks HuggingFace tidak bisa dibangun.
    # Menara teks memang langsung dibuang setelah bobot gambar termuat; yang dipakai hanya visual.
    model = CLIP(
        embed_dim=mc['embed_dim'],
        vision_cfg=CLIPVisionCfg(**mc['vision_cfg']),
        text_cfg=CLIPTextCfg(context_length=77, vocab_size=49408, width=512, heads=8, layers=1),
    )
    sisa = open_clip.load_checkpoint(model, str(berkas), strict=False)
    hilang = [k for k in sisa.missing_keys if k.startswith('visual')]
    if hilang:
        raise RuntimeError(f'bobot biomedclip tidak lengkap, kunci hilang: {hilang[:3]}')

    # CLIP menyimpan menara teks sebagai atribut terpisah, bukan satu submodul bernama "text".
    for atribut in ('transformer', 'token_embedding', 'positional_embedding', 'ln_final',
                    'text_projection', 'attn_mask'):
        if hasattr(model, atribut):
            delattr(model, atribut)
    gc.collect()
    model.eval()

    pra = isi.get('preprocess_cfg', {})
    mean, std = _normalisasi(pra.get('mean', (0.48145466, 0.4578275, 0.40821073)),
                             pra.get('std', (0.26862954, 0.26130258, 0.27577711)))
    return {'model': model, 'mean': mean, 'std': std}


def _muat_densenet() -> dict:
    if _berkas_model('densenet121') is None:
        raise BobotTidakAda('bobot densenet121 belum tersedia di server ini')
    _siapkan_lingkungan()
    import torchvision

    model = torchvision.models.densenet121(weights='IMAGENET1K_V1')
    model.eval()
    mean, std = _normalisasi(_RATA_IMAGENET, _SIMPANGAN_IMAGENET)
    return {'model': model, 'mean': mean, 'std': std}


_PEMUAT = {'dinov2': _muat_dinov2, 'biomedclip': _muat_biomedclip, 'densenet121': _muat_densenet}


def _ambil_model(nama: str) -> dict:
    with _KUNCI:
        entri = _MODEL.get(nama)
        if entri is None:
            entri = _PEMUAT[nama]()
            _MODEL[nama] = entri
        return entri


def model_dimuat() -> set[str]:
    with _KUNCI:
        return set(_MODEL)


def muat_semua(subset: str) -> None:
    if subset not in SUBSET_UKURAN:
        raise ValueError(f'subset tidak dikenal: {subset}')
    for nama in _NAMA_MODEL:
        _ambil_model(nama)


def set_threads(n: int) -> None:
    import torch
    torch.set_num_threads(max(1, int(n)))


# ------------------------------------------------------------------ dekode unggahan

def buka_berkas(data: bytes, batas_byte: int = 5_000_000):
    """Dekode unggahan menjadi RGB persegi (belum diperkecil ke ukuran subset)."""
    from PIL import Image, ImageOps

    if not data:
        raise GambarDitolak('Berkas kosong.')
    if len(data) > batas_byte:
        raise GambarDitolak('Ukuran berkas melebihi 5 MB.')

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as sumber:
                if sumber.format not in _FORMAT_DIIZINKAN:
                    raise GambarDitolak('Format gambar tidak didukung; gunakan PNG, JPEG, WebP, BMP, atau TIFF.')
                if sumber.width * sumber.height > _BATAS_PIKSEL:
                    raise GambarDitolak('Gambar terlalu besar; maksimal 40 megapiksel.')
                gambar = ImageOps.exif_transpose(sumber)
                gambar.load()
    except GambarDitolak:
        raise
    except Image.DecompressionBombError as salah:
        raise GambarDitolak('Gambar terlalu besar; maksimal 40 megapiksel.') from salah
    except (OSError, ValueError) as salah:
        raise GambarDitolak('Berkas gambar tidak dapat dibaca.') from salah

    if gambar.mode in ('RGBA', 'LA') or (gambar.mode == 'P' and 'transparency' in gambar.info):
        latar = Image.new('RGBA', gambar.size, (255, 255, 255, 255))
        gambar = Image.alpha_composite(latar, gambar.convert('RGBA'))
    gambar = gambar.convert('RGB')

    lebar, tinggi = gambar.size
    sisi = min(lebar, tinggi)
    kiri = (lebar - sisi) // 2
    atas = (tinggi - sisi) // 2
    if (lebar, tinggi) != (sisi, sisi):
        gambar = gambar.crop((kiri, atas, kiri + sisi, atas + sisi))
    return gambar


def siapkan_baku(gambar, subset: str) -> np.ndarray:
    """Potong persegi di tengah, perkecil bicubic ke ukuran asli subset, kembalikan uint8 HxWx3."""
    from PIL import Image

    if subset not in SUBSET_UKURAN:
        raise ValueError(f'subset tidak dikenal: {subset}')
    if gambar.mode != 'RGB':
        gambar = gambar.convert('RGB')

    lebar, tinggi = gambar.size
    sisi = min(lebar, tinggi)
    if (lebar, tinggi) != (sisi, sisi):
        kiri = (lebar - sisi) // 2
        atas = (tinggi - sisi) // 2
        gambar = gambar.crop((kiri, atas, kiri + sisi, atas + sisi))

    ukuran = SUBSET_UKURAN[subset]
    if gambar.size != (ukuran, ukuran):
        gambar = gambar.resize((ukuran, ukuran), Image.Resampling.BICUBIC)

    return np.ascontiguousarray(np.asarray(gambar, dtype=np.uint8))


# ------------------------------------------------------------------ fitur

def _teruskan(nama: str, model, x):
    import torch.nn.functional as F

    if nama == 'dinov2':
        return model.forward_features(x)[:, 0].float()
    if nama == 'biomedclip':
        return model.encode_image(x).float()
    return F.adaptive_avg_pool2d(F.relu(model.features(x)), 1).flatten(1)


def _sematan(nama: str, entri: dict, gambar_baku: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(gambar_baku).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    if x.shape[-1] != _UKURAN_MASUK:
        x = F.interpolate(x, size=(_UKURAN_MASUK, _UKURAN_MASUK), mode='bicubic',
                          align_corners=False).clamp_(0.0, 1.0)
    x = (x - entri['mean']) / entri['std']

    pandangan = []
    for balik in (False, True):
        dasar = torch.flip(x, dims=(3,)) if balik else x
        for putar in range(4):
            pandangan.append(torch.rot90(dasar, putar, dims=(2, 3)))

    with torch.inference_mode():
        fitur = _teruskan(nama, entri['model'], torch.cat(pandangan, dim=0))
        fitur = F.normalize(fitur.float(), dim=1).mean(dim=0)
        fitur = F.normalize(fitur, dim=0)
    return fitur.numpy().astype(np.float32, copy=False)


def fitur_klasik(img: np.ndarray) -> np.ndarray:
    """HSV 8x4x4 + LBP uniform (8,1)+(16,2) + GLCM 6 sifat x 3 jarak; 174 dimensi."""
    import cv2
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

    img = np.ascontiguousarray(img, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    warna = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    abu = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = np.concatenate([np.bincount(local_binary_pattern(abu, P, R, 'uniform').astype(int).ravel(),
                                      minlength=P + 2)
                          for P, R in ((8, 1), (16, 2))])
    g = graycomatrix(abu // 8, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    glcm = np.concatenate([graycoprops(g, p).mean(1)
                           for p in ('contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM')])
    return np.concatenate([warna, lbp, glcm]).astype(np.float32)


def _pastikan_baku(gambar_baku: np.ndarray, subset: str) -> np.ndarray:
    from PIL import Image

    larik = np.asarray(gambar_baku)
    if larik.ndim != 3 or larik.shape[2] != 3:
        raise ValueError('gambar_baku harus berupa larik HxWx3')
    larik = np.ascontiguousarray(larik, dtype=np.uint8)
    ukuran = SUBSET_UKURAN[subset]
    if larik.shape[:2] != (ukuran, ukuran):
        larik = siapkan_baku(Image.fromarray(larik), subset)
    if not larik.flags.writeable:
        larik = larik.copy()
    return larik


def fitur_untuk(subset: str, gambar_baku: np.ndarray) -> dict:
    if subset not in SUBSET_UKURAN:
        raise ValueError(f'subset tidak dikenal: {subset}')

    gambar_baku = _pastikan_baku(gambar_baku, subset)
    hasil = {nama: _sematan(nama, _ambil_model(nama), gambar_baku) for nama in _NAMA_MODEL}

    klasik = fitur_klasik(gambar_baku)
    hasil['klasik'] = klasik
    hasil['hsv'] = np.ascontiguousarray(klasik[_BAGIAN_KLASIK['Warna HSV']])
    return hasil

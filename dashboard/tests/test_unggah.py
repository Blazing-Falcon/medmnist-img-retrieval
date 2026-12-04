"""V4: unggahan lewat HTTP memberi top-10 yang sama dengan pemanggilan langsung, dan penolakannya."""
import io
import os
import re
import struct
import tempfile
import zlib

import numpy as np
import pytest
from PIL import Image

import main
from app import cari

POLA_UBIN = re.compile(r'href="/coba\?[^"]*&amp;g=(\d+)"')


def png_dari(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def unggah(klien, isi, subset="bloodmnist", metode="model3_fusi_rerank", nama="kueri.png"):
    return klien.post(f"/coba/unggah?subset={subset}&metode={metode}&n=10",
                      files={"berkas": (nama, isi, "image/png")})


def citra_uji(D, sub, i):
    """Citra uji ukuran asli dari db (WebP), sebagai larik uint8."""
    return np.asarray(Image.open(io.BytesIO(D.ubin_bytes(sub, "test", i, asli=True))).convert("RGB"))


@pytest.mark.parametrize("sub", ["bloodmnist", "pathmnist"])
def test_unggah_sama_dengan_fungsi_langsung(klien, db_siap, sub):
    rng = np.random.default_rng(13)
    for i in rng.choice(len(db_siap.label(sub, "test")), 5, replace=False):
        arr = citra_uji(db_siap, sub, int(i))
        langsung = main.hitung_unggahan(png_dari(arr), sub, 10)
        assert set(langsung) == set(db_siap.METODE)
        for metode in ("klasik", "model2_fusi", "model3_fusi_rerank", "model4_fusi_hsv"):
            r = unggah(klien, png_dari(arr), sub, metode)
            assert r.status_code == 200, r.text[:300]
            lewat_http = [int(x) for x in POLA_UBIN.findall(r.text)]
            assert lewat_http == langsung[metode][0].tolist(), (sub, int(i), metode)


def png_raksasa(w=20000, h=20000):
    """PNG sah dengan header 20000 x 20000; isinya tidak perlu dibaca untuk ditolak."""
    def potong(jenis, data):
        return struct.pack(">I", len(data)) + jenis + data + struct.pack(">I", zlib.crc32(jenis + data))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\0" * (w * 3 + 1) * 8)
    return b"\x89PNG\r\n\x1a\n" + potong(b"IHDR", ihdr) + potong(b"IDAT", idat) + potong(b"IEND", b"")


@pytest.mark.parametrize("nama,isi,status", [
    ("kosong.png", b"", 422),
    ("teks.png", b"ini bukan gambar" * 30, 422),
    ("raksasa.png", png_raksasa(), 422),
    ("lima_setengah_mb.png", b"\x89PNG" + b"\0" * 5_500_000, 422),
    ("enam_setengah_mb.png", b"\x89PNG" + b"\0" * 6_500_000, 413),
])
def test_unggah_ditolak(klien, db_siap, nama, isi, status):
    r = unggah(klien, isi, nama=nama)
    assert r.status_code == status
    assert 'role="alert"' in r.text


def test_unggah_tidak_menulis_ke_disk(klien, db_siap, monkeypatch):
    """Berkas 3 MB tetap di memori: berkas sementara apa pun membuat uji gagal."""
    def dilarang(*a, **k):
        raise AssertionError("unggahan ditulis ke berkas sementara")
    for nama in ("TemporaryFile", "NamedTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, nama, dilarang)
    arr = np.random.default_rng(0).integers(0, 256, (1000, 1000, 3), dtype=np.uint8)
    isi = png_dari(arr)
    assert 2_000_000 < len(isi) < 5_000_000
    sebelum = {os.path.join(a, f) for a, _, ff in os.walk(db_siap.DB) for f in ff}
    r = unggah(klien, isi)
    assert r.status_code == 200, r.text[:300]
    assert {os.path.join(a, f) for a, _, ff in os.walk(db_siap.DB) for f in ff} == sebelum


def test_server_sibuk_503(klien, db_siap, monkeypatch):
    monkeypatch.setattr(main.PENJAGA, "menunggu", main.ANTRE_MAKS)
    r = unggah(klien, png_dari(citra_uji(db_siap, "bloodmnist", 0)))
    assert r.status_code == 503 and "sibuk" in r.text


def test_batas_unggah_per_alamat(klien, db_siap, monkeypatch):
    monkeypatch.setattr(main, "UNGGAH_PER_MENIT", 1)
    monkeypatch.setattr(main.PENJAGA, "riwayat", main.collections.defaultdict(main.collections.deque))
    isi = png_dari(citra_uji(db_siap, "bloodmnist", 0))
    assert unggah(klien, isi).status_code == 200
    assert unggah(klien, isi).status_code == 429


@pytest.mark.parametrize("sub", ["bloodmnist", "pathmnist"])
def test_klik_hasil_jadi_kueri_baru(klien, db_siap, sub):
    """Citra latih sebagai kueri: dirinya tidak ikut hasil, dan halaman menautkan tetangganya."""
    g = int(db_siap.topk(sub, "model3_fusi_rerank", "s2")[0][0][0])
    vek = cari.vektor_galeri(sub, g)
    for metode in db_siap.METODE:
        idx, _ = cari.skor_langsung(sub, metode, vek, kecuali=g, k=10)
        assert g not in idx.tolist() and len(set(idx.tolist())) == 10, metode
    r = klien.get(f"/coba?subset={sub}&g={g}")
    assert r.status_code == 200 and f"Citra latih #{g}" in r.text
    assert len(POLA_UBIN.findall(r.text)) == 10

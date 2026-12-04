"""V4 + smoke: setiap rute 200, angka di halaman sama dengan db, unggahan ditolak dengan pesan."""
import io
import os
import re

import pytest
from PIL import Image

RUTE = ["/", "/coba", "/bandingkan", "/rerank", "/hasil"]
SUBSET = ["bloodmnist", "pathmnist"]


def png(w=64, h=64, warna=(190, 120, 90)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), warna).save(b, "PNG")
    return b.getvalue()


@pytest.mark.parametrize("rute", RUTE)
def test_rute_200(klien, rute):
    r = klien.get(rute)
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_sehat_teks(klien):
    r = klien.get("/sehat")
    assert r.status_code == 200
    assert r.text.strip() == "ok"


@pytest.mark.parametrize("rute", RUTE + ["/kesehatan", "/sehat"])
def test_kepala_alias_get(klien, rute):
    """HEAD pada setiap halaman harus 200, seperti GET: pemeriksa tautan memakai HEAD."""
    assert klien.head(rute).status_code == 200


@pytest.mark.parametrize("subset", SUBSET)
def test_angka_hasil_sama_dengan_db(klien, db_siap, subset):
    D = db_siap
    m = D.sel(subset, "model3_fusi_rerank", "s2")
    assert m, f"sel {subset} tidak dibangun"
    angka = D.format_angka(m["test"]["ACC@1"])
    r = klien.get(f"/hasil?subset={subset}")
    assert angka in r.text


def test_angka_beranda_dari_db(klien, db_siap):
    D = db_siap
    m = D.sel("bloodmnist", "model3_fusi_rerank", "s2")
    assert D.format_angka(m["test"]["ACC@1"]) in klien.get("/").text


def test_hasil_tanpa_kueri_memakai_contoh(klien, db_siap):
    contoh = db_siap.contoh("bloodmnist")
    assert contoh and contoh.get("contoh"), "contoh.json kosong"
    assert klien.get("/hasil?subset=bloodmnist").status_code == 200


def test_ubin_dan_gambar_404(klien):
    assert klien.get("/gambar/bloodmnist/test/0.webp").status_code == 200
    assert klien.get("/gambar/bloodmnist/test/99999999.webp").status_code == 404
    assert klien.get("/gambar/bloodmnist/asing/0.webp").status_code == 404


def test_unggah_png_diterima(klien, db_siap):
    r = klien.post("/coba/unggah?subset=bloodmnist&n=3",
                   files={"berkas": ("contoh.png", png(), "image/png")})
    assert r.status_code == 200
    assert 'id="isi-hasil"' in r.text


@pytest.mark.parametrize("nama,isi", [
    ("kosong.png", b""),
    ("teks.png", b"ini bukan gambar" * 30),
    ("besar.png", png() + b"\0" * 5_000_001),
])
def test_unggah_ditolak(klien, db_siap, nama, isi):
    r = klien.post("/coba/unggah?subset=bloodmnist",
                   files={"berkas": (nama, isi, "image/png")})
    assert r.status_code == 422
    assert 'role="alert"' in r.text


def test_gambar_terlalu_besar_ditolak(klien, db_siap):
    b = io.BytesIO()
    Image.new("RGB", (7000, 6000), (10, 20, 30)).save(b, "JPEG", quality=60)
    r = klien.post("/coba/unggah?subset=bloodmnist",
                   files={"berkas": ("raksasa.jpg", b.getvalue(), "image/jpeg")})
    assert r.status_code == 422
    assert 'role="alert"' in r.text


def test_header_keamanan(klien):
    r = klien.get("/")
    assert "'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_templat_tanpa_angka_metrik():
    """Angka ACC@1 tidak boleh ditulis langsung di templat; harus dari db."""
    import data as D
    akar = os.path.join(D.BASE, "app", "templat")
    pola = re.compile(r"\b\d{2}\.\d{2}\b")
    temuan = []
    for nama in sorted(os.listdir(akar)):
        if not nama.endswith(".html"):
            continue
        with open(os.path.join(akar, nama), encoding="utf-8") as f:
            for i, baris in enumerate(f, 1):
                if pola.search(baris) and "{{" not in baris:
                    temuan.append(f"{nama}:{i}: {baris.strip()[:70]}")
    assert not temuan, temuan[:5]


def test_semua_tautan_terbuka(klien):
    """Tautan internal di setiap halaman harus 200, tidak boleh 404."""
    rusak = []
    for rute in RUTE:
        html = klien.get(rute).text
        for href in set(re.findall(r'href="(/[^"#]*)"', html)):
            if href.startswith("/statik/"):
                continue
            if klien.get(href.replace("&amp;", "&")).status_code != 200:
                rusak.append((rute, href))
    assert not rusak, rusak


def test_tautan_terjangkau_semua_200(klien):
    """Setiap tautan yang bisa dicapai dari halaman mana pun harus 200, bukan 404.

    Menjelajah lebih dari satu langkah, jadi tautan navigasi ke halaman yang belum
    dibuat tetap tertangkap walau bukan berasal dari salah satu dari lima rute dasar.
    """
    rusak = []
    dilihat = set()
    antre = list(RUTE)
    while antre and len(dilihat) < 40:
        rute = antre.pop(0)
        if rute in dilihat:
            continue
        dilihat.add(rute)
        r = klien.get(rute)
        if r.status_code != 200:
            rusak.append((rute, r.status_code))
            continue
        if "text/html" not in r.headers["content-type"]:
            continue
        for href in set(re.findall(r'href="(/[^"#]*)"', r.text)):
            if href.startswith("/statik/"):
                continue
            tautan = href.replace("&amp;", "&")
            if tautan not in dilihat:
                antre.append(tautan)
    assert not rusak, rusak
    assert "/coba" in dilihat and "/hasil" in dilihat, sorted(dilihat)

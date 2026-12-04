"""V6 di peramban sungguhan (Playwright): tata letak, galat konsol, angka, dan alur papan ketik.

Lambat; jalankan dengan `pytest -m lambat`. Memakai Chromium Playwright, atau peramban sistem
lewat PW_CHANNEL (misalnya `msedge`). Tangkapan layar ditulis ke DASH_BUKTI bila diset.
"""
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytestmark = pytest.mark.lambat
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HALAMAN = {"1-beranda": "/", "2-coba": "/coba", "3-bandingkan": "/bandingkan",
           "4-reranking": "/rerank", "5-hasil": "/hasil"}
UKURAN = {"1280": (1280, 900), "390": (390, 844)}


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)], cwd=HERE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/sehat", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    yield url
    p.terminate()
    p.wait(10)


@pytest.fixture(scope="module")
def peramban():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("PW_CHANNEL") or None)
        yield b
        b.close()


def halaman_baru(peramban, tema, lebar, tinggi):
    ctx = peramban.new_context(viewport={"width": lebar, "height": tinggi})
    ctx.add_init_script(f"localStorage.setItem('tema-dash', '{tema}')")
    pg = ctx.new_page()
    galat = []
    pg.on("console", lambda m: galat.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: galat.append(str(e)))
    return ctx, pg, galat


@pytest.mark.parametrize("tema", ["terang", "gelap"])
@pytest.mark.parametrize("ukuran", sorted(UKURAN))
def test_halaman_tanpa_galat_dan_tanpa_gulir_samping(server, peramban, tema, ukuran):
    ctx, pg, galat = halaman_baru(peramban, tema, *UKURAN[ukuran])
    bukti = os.environ.get("DASH_BUKTI")
    lebar_lebih = {}
    for nama, rute in HALAMAN.items():
        pg.goto(server + rute, wait_until="networkidle")
        assert pg.evaluate("document.documentElement.dataset.theme") == tema
        w = pg.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
        if w[0] > w[1]:
            lebar_lebih[nama] = w
        if bukti:
            os.makedirs(bukti, exist_ok=True)
            pg.screenshot(path=os.path.join(bukti, f"{tema}-{nama}-{ukuran}.png"), full_page=True)
    ctx.close()
    assert not galat, galat
    assert not lebar_lebih, lebar_lebih


def test_acc1_di_halaman_sama_dengan_db(server, peramban, db_siap):
    ctx, pg, _ = halaman_baru(peramban, "terang", 1280, 900)
    for rute in ("/", "/hasil"):
        pg.goto(server + rute)
        teks = pg.inner_text("body")
        for m in db_siap.METODE:
            v = db_siap.sel("bloodmnist", m, "s2")["test"]["ACC@1"]
            assert db_siap.format_angka(v) in teks, (rute, m)
    ctx.close()


def test_alur_papan_ketik_pilih_kueri_dan_ganti_tema(server, peramban):
    """Hanya papan ketik: Beranda -> Coba -> kueri acak -> 10 hasil -> hasil jadi kueri baru -> tema gelap."""
    ctx, pg, galat = halaman_baru(peramban, "terang", 1280, 900)
    pg.goto(server + "/")

    def tab_sampai(cocok, batas=80):
        for _ in range(batas):
            pg.keyboard.press("Tab")
            if pg.evaluate("document.activeElement && document.activeElement.outerHTML.slice(0, 300)") \
                    and cocok(pg.evaluate("document.activeElement.outerHTML.slice(0, 300)")):
                return
        raise AssertionError("elemen tidak terjangkau dengan Tab")

    tab_sampai(lambda h: "Coba temu kembali" in h and "tombol" in h)
    pg.keyboard.press("Enter")
    pg.wait_for_url(re.compile(r"/coba"))
    tab_sampai(lambda h: "Acak kueri lain" in h)
    pg.keyboard.press("Enter")
    pg.wait_for_url(re.compile(r"q=\d+"))
    pg.wait_for_load_state("networkidle")
    assert pg.locator("#isi-hasil a.ubin").count() == 10
    tab_sampai(lambda h: 'class="ubin' in h)
    pg.keyboard.press("Enter")
    pg.wait_for_url(re.compile(r"g=\d+"))
    pg.wait_for_selector("text=Citra latih #")
    assert pg.locator("#isi-hasil a.ubin").count() == 10
    tab_sampai(lambda h: 'data-tema="gelap"' in h)
    pg.keyboard.press("Enter")
    assert pg.evaluate("document.documentElement.dataset.theme") == "gelap"
    ctx.close()
    assert not galat, galat


def test_unggah_lewat_peramban_dan_galat_di_bawah_zona(server, peramban, tmp_path, db_siap):
    import io
    from PIL import Image
    ctx, pg, galat = halaman_baru(peramban, "terang", 1280, 900)
    pg.goto(server + "/coba?sumber=unggah")
    teks = tmp_path / "bukan.png"
    teks.write_bytes(b"bukan gambar" * 40)
    pg.set_input_files("#berkas", str(teks))
    pg.click("text=Cari citra serupa")
    pg.wait_for_selector("#galat-unggah [role=alert]")
    assert pg.locator("#isi-hasil").count() == 1
    gambar = tmp_path / "uji.png"
    Image.open(io.BytesIO(db_siap.ubin_bytes("bloodmnist", "test", 3, asli=True))).save(gambar)
    pg.set_input_files("#berkas", str(gambar))
    pg.click("text=Cari citra serupa")
    pg.wait_for_selector("#isi-hasil a.ubin", timeout=120_000)
    assert pg.locator("#isi-hasil a.ubin").count() == 10
    ctx.close()
    assert [g for g in galat if "422" not in g] == [], galat

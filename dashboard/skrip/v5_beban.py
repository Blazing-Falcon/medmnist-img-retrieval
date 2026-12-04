"""V5: memori puncak dan kecepatan server uvicorn sebagai proses terpisah.

Untuk tiap DASH_THREADS (2 dan 4): waktu mulai dingin sampai /sehat menjawab, 50 tampilan halaman,
20 unggahan berurutan per subset (yang pertama memuat model), lalu 3 unggahan serentak.
Memori puncak dibaca dari psutil `peak_wset` (Windows) proses interpreter, dan dari jumlah `rss`
pohon proses yang dipantau tiap 50 ms.

Jalankan dari dashboard/:  python skrip/v5_beban.py <berkas_keluaran.json>
"""
import concurrent.futures as cf
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import requests
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import data as D  # noqa: E402

HALAMAN = ["/", "/coba", "/coba?subset=pathmnist", "/bandingkan", "/bandingkan?subset=pathmnist",
           "/rerank", "/rerank?subset=pathmnist", "/hasil", "/hasil?subset=pathmnist&metrik=mAP",
           "/coba?sumber=unggah"]
METODE = "model3_fusi_rerank"
N_UNGGAH = 20


def port_bebas():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pohon(p):
    """Proses server beserta anaknya; python.exe venv di Windows menjalankan interpreter sebagai anak."""
    try:
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return [p]


def puncak(p):
    return max(getattr(m, "peak_wset", m.rss) for m in (q.memory_info() for q in pohon(p)))


def rss(p):
    return sum(q.memory_info().rss for q in pohon(p))


class Pantau(threading.Thread):
    """Mencatat rss maksimum; cadangan untuk sistem tanpa peak_wset."""

    def __init__(self, p):
        super().__init__(daemon=True)
        self.p, self.maks, self.jalan = p, 0, True

    def run(self):
        while self.jalan:
            try:
                self.maks = max(self.maks, rss(self.p))
            except psutil.Error:
                return
            time.sleep(0.05)


def unggah(url, sub, data):
    t = time.perf_counter()
    r = requests.post(f"{url}/coba/unggah?subset={sub}&metode={METODE}&n=10", timeout=300,
               files={"berkas": ("kueri.png", data, "image/png")})
    return r.status_code, time.perf_counter() - t


def satu_putaran(benang):
    env = dict(os.environ, DASH_THREADS=str(benang), DASH_UNGGAH_PER_MENIT="1000")
    env.pop("DASH_PRELOAD", None)
    port = port_bebas()
    url = f"http://127.0.0.1:{port}"
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)], cwd=HERE, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = psutil.Process(proc.pid)
    pantau = Pantau(p)
    pantau.start()
    out = {"benang": benang}
    try:
        with requests.Session() as c:
            while True:
                try:
                    if c.get(url + "/sehat", timeout=5).status_code == 200:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.05)
            out["mulai_dingin_detik"] = round(time.perf_counter() - t0, 2)
            out["memori_setelah_mulai_mb"] = round(rss(p) / 2**20)

            lama = []
            for i in range(50):
                t = time.perf_counter()
                r = c.get(url + HALAMAN[i % len(HALAMAN)], timeout=60)
                assert r.status_code == 200, (HALAMAN[i % len(HALAMAN)], r.status_code)
                lama.append(time.perf_counter() - t)
            out["halaman_ms"] = {"p50": round(1000 * float(np.percentile(lama, 50)), 1),
                                 "p95": round(1000 * float(np.percentile(lama, 95)), 1)}

            out["unggah"] = {}
            for sub in D.SUBSET:
                rng = np.random.default_rng(5)
                pilih = rng.choice(D.meta(sub)["n"]["test"], N_UNGGAH, replace=False)
                waktu, kode = [], []
                for q in pilih:
                    b = io.BytesIO()
                    Image.open(io.BytesIO(D.ubin_bytes(sub, "test", int(q), asli=True))).save(b, "PNG")
                    s, dt = unggah(url, sub, b.getvalue())
                    kode.append(s)
                    waktu.append(dt)
                hangat = waktu[1:]
                out["unggah"][sub] = {"pertama_detik": round(waktu[0], 2),
                                      "hangat_p50_detik": round(float(np.percentile(hangat, 50)), 3),
                                      "hangat_p95_detik": round(float(np.percentile(hangat, 95)), 3),
                                      "status": sorted(set(kode))}
            out["memori_setelah_unggah_mb"] = round(rss(p) / 2**20)

            b = io.BytesIO()
            Image.open(io.BytesIO(D.ubin_bytes("pathmnist", "test", 7, asli=True))).save(b, "PNG")
            with cf.ThreadPoolExecutor(3) as ex:
                hasil = list(ex.map(lambda _: unggah(url, "pathmnist", b.getvalue()), range(3)))
            out["serentak_3"] = [{"status": s, "detik": round(dt, 2)} for s, dt in hasil]
            out["masih_hidup"] = proc.poll() is None and c.get(url + "/sehat", timeout=5).status_code == 200
            out["puncak_wset_mb"] = round(puncak(p) / 2**20)
    finally:
        pantau.jalan = False
        anak = pohon(p)[1:]
        proc.terminate()
        proc.wait(30)
        for q in anak:
            try:
                q.terminate()
            except psutil.Error:
                pass
    out["puncak_rss_terpantau_mb"] = round(pantau.maks / 2**20)
    return out


def main(keluar):
    hasil = {"db": D.DB, "cpu": psutil.cpu_count(logical=False), "cpu_logis": psutil.cpu_count(),
             "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "putaran": []}
    for benang in (2, 4):
        r = satu_putaran(benang)
        print(json.dumps(r, indent=1), flush=True)
        hasil["putaran"].append(r)
    with open(keluar, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v5.json")

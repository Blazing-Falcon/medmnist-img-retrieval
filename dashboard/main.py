"""Aplikasi FastAPI dashboard.

Jalankan:  uvicorn main:app --host 127.0.0.1 --port 8000   (dari folder dashboard/)
"""
import asyncio
import collections
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.formparsers import MultiPartParser

import data as D
from app import cari
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
log = logging.getLogger("dashboard")

BATAS_BYTE = 5_000_000
# Permintaan unggah di atas ini ditolak sebelum diurai; di bawahnya berkas tetap di memori,
# karena Starlette menulis bagian di atas spool_max_size ke berkas sementara.
BATAS_PERMINTAAN = 6 * 1024 * 1024
MultiPartParser.spool_max_size = BATAS_PERMINTAAN
ANTRE_MAKS = 3
UNGGAH_PER_MENIT = int(os.environ.get("DASH_UNGGAH_PER_MENIT", "10"))
# X-Forwarded-For hanya dipercaya bila reverse proxy sendiri yang mengisinya
PERCAYA_PROXY = os.environ.get("DASH_PROXY") == "1"


@asynccontextmanager
async def umur(_app):
    if os.environ.get("DASH_PRELOAD") == "1":
        from app import inferensi
        await run_in_threadpool(inferensi.muat_semua)
    yield


app = FastAPI(title="Dashboard Temu Kembali Citra Medis", lifespan=umur)
app.mount("/statik", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="statik")
tpl = Jinja2Templates(directory=os.path.join(BASE, "app", "templat"))

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; font-src 'self'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")


@app.middleware("http")
async def kepala_keamanan(request: Request, call_next):
    if request.method == "POST":
        panjang = request.headers.get("content-length")
        if panjang is None or not panjang.isdigit() or int(panjang) > BATAS_PERMINTAAN:
            r = kartu_galat(request, "bloodmnist", "Ukuran berkas melebihi 5 MB.", 413)
        else:
            r = await call_next(request)
    else:
        r = await call_next(request)
    r.headers["Content-Security-Policy"] = CSP
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "same-origin"
    return r

METRIK_LABEL = {"ACC@1": "ACC@1", "ACC@5": "ACC@5", "mMV@5": "mMV@5", "mAP@5": "mAP@5",
                "P@10": "P@10", "mAP": "mAP"}
SUB_LABEL = {"bloodmnist": "BloodMNIST", "pathmnist": "PathMNIST"}
SCEN_LABEL = {"s1": "S1", "s2": "S2", "s3": "S3"}
SCEN_PANJANG = {"s1": "S1 (citra asli)", "s2": "S2 (+8 orientasi)", "s3": "S3 (+praproses warna)"}


def konteks(request, aktif, **kw):
    situs = D.config()
    sub = kw.pop("subset", None) or "bloodmnist"
    if sub not in D.tersedia():
        sub = next(iter(D.tersedia()), "bloodmnist")
    ctx = {
        "request": request, "aktif": aktif, "situs": situs, "subset": sub,
        "contoh": D.contoh(sub), "kode_path": D.kode_kelas("pathmnist") if "pathmnist" in D.tersedia() else [],
        "subset_nama": SUB_LABEL.get(sub, sub), "nama_subset": SUB_LABEL, "tersedia": D.tersedia(),
        "metode_label": D.label_metode(sub), "metode_urut": D.METODE,
        "kelas": D.kelas(sub), "kode": D.kode_kelas(sub),
        "fmt": D.format_angka, "persen": D.persen, "Q": request.query_params,
        "url_ubin": ubin_url, "sel": D.sel, "n_train": D.meta(sub)["n"]["train"],
        "n_test": D.meta(sub)["n"]["test"], "contoh_data": D.contoh(sub),
    }
    ctx.update(kw)
    return ctx


def nilai_mahbod(model, sub, metrik):
    """Angka Mahbod dkk. untuk satu model fondasi; None bila metrik itu tidak dilaporkan."""
    return D.metrik()["mahbod_dkk"].get(model, {}).get(sub, {}).get(metrik)


def kueri_uji(sub, q, bawaan=True):
    n = len(D.label(sub, "test"))
    if q is None or not str(q).isdigit():
        if not bawaan:
            return 0
        q = D.contoh(sub).get("bawaan")
        if q is None:
            q = 0
    q = int(q)
    if q < 0 or q >= n:
        q = 0
    return q


def qr_tautan(request):
    """QR SVG ke laporan (dari config) memakai segno; kosong bila tautan belum diisi."""
    url = D.config().get("tautan_laporan")
    if not url:
        return ""
    try:
        import segno
        buf = io.StringIO()
        segno.make(url, error="m").save(buf, kind="svg", scale=3, border=0,
                                        dark="#1b1a17", light=None, xmldecl=False, svgclass=None,
                                        lineclass=None)
        return buf.getvalue()
    except Exception:
        return ""


def ubin_url(sub, split, i, asli=None):
    if asli is None:
        asli = split == "test"
    akhiran = ".webp?asli=1" if asli else ".webp"
    return f"/gambar/{sub}/{split}/{int(i)}{akhiran}"


@app.get("/gambar/{sub}/{split}/{i}.webp")
def gambar(sub, split, i: int, asli: int = 0):
    if sub not in D.SUBSET or split not in ("train", "test"):
        raise HTTPException(404)
    try:
        b = D.ubin_bytes(sub, split, i, asli=bool(asli))
    except (IndexError, FileNotFoundError):
        raise HTTPException(404)
    return Response(b, media_type="image/webp",
                    headers={"Cache-Control": "public, max-age=604800"})


@app.api_route("/kesehatan", methods=["GET", "HEAD"])
@app.api_route("/sehat", methods=["GET", "HEAD"])
def kesehatan():
    """Status, versi db (waktu manifest), dan model yang sudah dimuat; tanpa memuat torch."""
    import sys
    dimuat = sorted(sys.modules["app.inferensi"].model_dimuat()) if "app.inferensi" in sys.modules else []
    return JSONResponse({"status": "ok", "db_versi": D.manifest().get("dibuat") or D.metrik().get("dibuat"),
                         "subset": sorted(D.tersedia()), "model_dimuat": dimuat})


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def beranda(request: Request):
    M = D.metrik()
    sub = "bloodmnist"
    acc = {m: D.sel(sub, m, "s2")["test"]["ACC@1"] for m in D.METODE if D.sel(sub, m, "s2")}
    mahbod = M["mahbod_dkk"]
    contoh = D.contoh(sub)
    q = contoh.get("bawaan") or 0
    idx3, sim3 = cari.hasil_tersimpan(sub, "model3_fusi_rerank", "s2", q, 10)
    yg = D.label(sub, "train")
    yq = D.label(sub, "test")[q]
    dumbbell = {}
    for m in ("densenet121", "biomedclip", "model1_dinov2", "model2_fusi", "model3_fusi_rerank"):
        a, b = D.sel(sub, m, "s1"), D.sel(sub, m, "s2")
        if a and b:
            dumbbell[m] = (a["test"]["ACC@1"], b["test"]["ACC@1"])
    path = "pathmnist"
    p3 = D.sel(path, "model3_fusi_rerank", "s2")
    per_kelas = kelas_path = pasangan = None
    if p3:
        per_kelas = p3["test"]["ACC@1 per kelas"]
        kelas_path = D.kelas(path)
        urut = sorted(range(len(per_kelas)), key=lambda i: -per_kelas[i])
        dua_terlemah = sorted(range(len(per_kelas)), key=lambda i: per_kelas[i])[:2]
        kp = os.path.join(D.DB, path, "konfusi_model3_fusi_rerank_s2.npy")
        if os.path.exists(kp):
            K = np.load(kp)
            a, b = dua_terlemah
            pasangan = (a, b, int(K[a, b] + K[b, a]), int(K.sum() - np.trace(K)))
    # kelas yang paling sering tertukar dengan kelas kueri contoh BloodMNIST (Model 3 S2)
    Kb = np.load(os.path.join(D.DB, sub, "konfusi_model3_fusi_rerank_s2.npy"))
    baris_kb = Kb[int(yq)].copy()
    baris_kb[int(yq)] = -1
    asing_blood = int(baris_kb.argmax())
    klaim = {
        "acc_blood": acc.get("model3_fusi_rerank"),
        "uni_blood": nilai_mahbod("UNI", sub, "ACC@1"),
        "uni": nilai_mahbod("UNI", path, "ACC@1"),
        "conch": nilai_mahbod("CONCH", path, "ACC@1"),
        "path_acc": p3["test"]["ACC@1"] if p3 else None,
    }
    klaim["setara_uni"] = abs(klaim["acc_blood"] - klaim["uni_blood"]) <= 1.0 if klaim["uni_blood"] else None
    klaim["di_bawah_conch"] = klaim["path_acc"] < klaim["conch"] if klaim["conch"] else None
    baris_g1 = [{"metode": m, "nilai": acc[m], "ci": D.sel(sub, m, "s2")["test"].get("ACC@1 CI95")}
                for m in D.METODE if m in acc]
    baris_g3 = [{"metode": m, "s1": a, "s2": b} for m, (a, b) in dumbbell.items()]
    ref = {"conch": nilai_mahbod("CONCH", sub, "ACC@1"), "uni": nilai_mahbod("UNI", sub, "ACC@1")}
    return tpl.TemplateResponse(request, "beranda.html", konteks(
        request, "beranda", subset=sub, acc=acc, mahbod=mahbod, contoh=contoh, q=q,
        idx3=idx3, sim3=sim3, yg=yg, yq=int(yq), dumbbell=dumbbell, path=path,
        path_label=SUB_LABEL[path], per_kelas=per_kelas, kelas_path=kelas_path,
        urut=(urut if p3 else None),
        dua_terlemah=(dua_terlemah if p3 else None), pasangan=pasangan, klaim=klaim, p3=p3, ref=ref,
        baris_g1=baris_g1, baris_g3=baris_g3, qr=qr_tautan(request), label_asli=D.kelas(sub)[int(yq)],
        meta_blood=D.meta("bloodmnist"), meta_path=D.meta(path), asing_blood=asing_blood,
        ribuan=lambda x: f"{x:,}".replace(",", ".")))


def isi_kueri(sub, q, g, metode, n):
    """Hasil untuk kueri uji `q` (top-k tersimpan) atau citra latih `g` (vektor galeri, tanpa dirinya)."""
    yg = D.label(sub, "train")
    if g is not None and str(g).isdigit() and int(g) < len(yg):
        g = int(g)
        hasil = cari.skor_langsung(sub, metode, cari.vektor_galeri(sub, g), kecuali=g, k=n)
        yq, q, mode = int(yg[g]), None, "galeri"
    else:
        g = None
        q = kueri_uji(sub, q)
        hasil = cari.hasil_tersimpan(sub, metode, "s2", q, n)
        yq, mode = int(D.label(sub, "test")[q]), "uji"
    return dict(subset=sub, q=q, g=g, metode=metode, n=n, hasil=hasil, mode=mode, yq=yq,
                label_asli=D.kelas(sub)[yq], yg=yg, url_ubin=ubin_url,
                kepercayaan=cari.kepercayaan(float(hasil[1][0]), D.ambang_ood(sub).get(metode)))


def baku_coba(subset, metode, n):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    if metode not in D.METODE or D.sel(sub, metode, "s2") is None:
        metode = "model3_fusi_rerank"
    return sub, metode, max(1, min(int(n), 10))


@app.api_route("/coba", methods=["GET", "HEAD"], response_class=HTMLResponse)
def coba(request: Request, subset: str = "bloodmnist", q: str | None = None, g: str | None = None,
         metode: str = "model3_fusi_rerank", n: int = 10, sumber: str = "uji"):
    sub, metode, n = baku_coba(subset, metode, n)
    isi = isi_kueri(sub, q, g, metode, n)
    if sumber == "unggah":
        isi.update(hasil=None, mode="unggah")
    ctx = konteks(request, "coba", sumber=sumber,
                  q_acak=int(np.random.default_rng().integers(len(D.label(sub, "test")))), **isi)
    return tpl.TemplateResponse(request, "coba.html", ctx)


class Penjaga:
    """Satu inferensi sekaligus; lebih dari ANTRE_MAKS yang menunggu langsung ditolak 503."""

    def __init__(self):
        self.kunci = threading.Lock()
        self.menunggu = 0
        self.riwayat = collections.defaultdict(collections.deque)

    def masuk_antre(self):
        with self.kunci:
            if self.menunggu >= ANTRE_MAKS:
                return False
            self.menunggu += 1
            return True

    def keluar_antre(self):
        with self.kunci:
            self.menunggu -= 1

    def boleh(self, ip):
        """Batas UNGGAH_PER_MENIT unggahan per alamat dalam 60 detik terakhir."""
        kini = time.monotonic()
        with self.kunci:
            r = self.riwayat[ip]
            while r and kini - r[0] > 60:
                r.popleft()
            if len(r) >= UNGGAH_PER_MENIT:
                return False
            r.append(kini)
            return True


PENJAGA = Penjaga()
_SATU_INFERENSI = asyncio.Semaphore(1)


def alamat_klien(request):
    if PERCAYA_PROXY:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            # entri paling kanan ditambahkan oleh proxy kita sendiri, jadi tidak bisa dipalsukan klien
            return xff.split(",")[-1].strip()
    return request.client.host if request.client else "?"


# Galat unggahan tampil di bawah zona unggah, bukan menggantikan kartu hasil.
KEPALA_GALAT = {"HX-Retarget": "#galat-unggah", "HX-Reswap": "innerHTML", "HX-Reselect": "#galat-isi"}


def kartu_galat(request, sub, pesan, status, ulang=False):
    return tpl.TemplateResponse(request, "kartu_galat.html",
                                konteks(request, "coba", subset=sub, pesan=pesan, ulang=ulang),
                                status_code=status, headers=KEPALA_GALAT)


def hitung_unggahan(data, sub, n):
    from app import inferensi

    im = inferensi.buka_berkas(data, BATAS_BYTE)
    vek = inferensi.fitur_untuk(sub, inferensi.siapkan_baku(im, sub))
    vek.update(cari.siapkan_klasik(vek.pop("klasik"), D.klasik_stat(sub)))
    return cari.cari_vektor(sub, vek, k=n)


@app.post("/coba/unggah", response_class=HTMLResponse)
async def coba_unggah(request: Request, berkas: UploadFile, subset: str = "bloodmnist",
                      metode: str = "model3_fusi_rerank", n: int = 10):
    from app import inferensi

    sub = subset if subset in D.tersedia() else "bloodmnist"
    n = max(1, min(int(n), 10))
    if not PENJAGA.boleh(alamat_klien(request)):
        return kartu_galat(request, sub, "Terlalu banyak unggahan dari alamat ini. Tunggu satu menit.", 429)
    data = await berkas.read(BATAS_BYTE + 1)
    if not PENJAGA.masuk_antre():
        return kartu_galat(request, sub, "Server sedang sibuk, coba lagi.", 503, ulang=True)
    try:
        async with _SATU_INFERENSI:
            hasil = await run_in_threadpool(hitung_unggahan, data, sub, n)
    except inferensi.GambarDitolak as e:
        return kartu_galat(request, sub, str(e), 422)
    except inferensi.BobotTidakAda:
        return kartu_galat(request, sub, "Model belum tersedia di server ini.", 503)
    except Exception:
        log.exception("unggahan gagal dihitung")
        return kartu_galat(request, sub, "Terjadi galat saat menghitung. Coba lagi.", 500, ulang=True)
    finally:
        PENJAGA.keluar_antre()
    metode = metode if metode in hasil else "model3_fusi_rerank"
    return tpl.TemplateResponse(request, "kartu_hasil.html", konteks(
        request, "coba", subset=sub, metode=metode, n=n, hasil=hasil[metode], url_ubin=ubin_url,
        kepercayaan=cari.kepercayaan(float(hasil[metode][1][0]), D.ambang_ood(sub).get(metode)),
        label_asli=None, yq=None, mode="unggah", semua=hasil, yg=D.label(sub, "train"), y_test=None))


KETERANGAN_METODE = {"densenet121": "CNN ImageNet", "biomedclip": "model fondasi medis",
                     "model1_dinov2": "self-supervised", "model2_fusi": "DINOv2 + BiomedCLIP",
                     "model3_fusi_rerank": "DBA/αQE, usulan", "model4_fusi_hsv": "analisis lanjutan"}


def sidebar(sub):
    return {"q_acak": int(np.random.default_rng().integers(len(D.label(sub, "test"))))}


@app.api_route("/bandingkan", methods=["GET", "HEAD"], response_class=HTMLResponse)
def bandingkan(request: Request, subset: str = "bloodmnist", q: str | None = None):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    qq = kueri_uji(sub, q)
    semua = cari.semua_tersimpan(sub, qq, "s2", 5)
    yq = int(D.label(sub, "test")[qq])
    baris = []
    for m in D.METODE:
        if m not in semua:
            continue
        idx, sim = semua[m]
        baris.append({"metode": m, "idx": idx, "sim": sim,
                      "benar": int((D.label(sub, "train")[idx] == yq).sum())})
    ket = dict(KETERANGAN_METODE, klasik=("histogram warna" if D.label_metode(sub)["klasik"].endswith("HSV")
                                          else "warna + tekstur"))
    return tpl.TemplateResponse(request, "bandingkan.html", konteks(
        request, "bandingkan", subset=sub, q=qq, baris=baris, url_ubin=ubin_url, keterangan=ket,
        yq=yq, kelas_kueri=D.kelas(sub)[yq], yg=D.label(sub, "train"), **sidebar(sub)))


@app.api_route("/rerank", methods=["GET", "HEAD"], response_class=HTMLResponse)
def rerank(request: Request, subset: str = "bloodmnist", q: str | None = None):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    qq = kueri_uji(sub, q)
    i2, s2 = cari.hasil_tersimpan(sub, "model2_fusi", "s2", qq, 5)
    i3, s3 = cari.hasil_tersimpan(sub, "model3_fusi_rerank", "s2", qq, 5)
    pr = D.peringkat_m2(sub)
    m2pos = None
    if pr is not None:
        urut2 = list(i2)
        m2pos = {int(v): k + 1 for k, v in enumerate(urut2)}
    baris3 = []
    pos2 = {int(v): k + 1 for k, v in enumerate(i2)}
    for urut, v in enumerate(i3):
        v = int(v)
        lama = pos2.get(v)
        r2 = int(pr[qq][urut]) if pr is not None else None
        if lama is not None:
            d = lama - (urut + 1)
            label = "tetap" if d == 0 else (f"naik {d}" if d > 0 else f"turun {-d}")
        else:
            label = f"baru, dari #{r2}" if r2 is not None else "baru"
        baris3.append({"idx": v, "label": label, "r2": r2, "lama": lama, "baru": True if lama is None else False})
    yq = int(D.label(sub, "test")[qq])
    return tpl.TemplateResponse(request, "rerank.html", konteks(
        request, "rerank", subset=sub, q=qq, i2=i2, s2=s2, baris3=baris3, url_ubin=ubin_url,
        yq=yq, kelas_kueri=D.kelas(sub)[yq], pr_tersedia=pr is not None, yg=D.label(sub, "train"),
        **sidebar(sub)))


def uji_lengkap(sub, metode, sk):
    """Metrik uji satu sel; mAP penuh yang tidak dihitung di db diambil dari berkas hasil riset."""
    t = dict(D.sel(sub, metode, sk)["test"])
    t["mAP sumber"] = "db"
    if t.get("mAP") is None:
        r = D.metrik()["rujukan"].get(f"{sub}|{metode}|{sk}", {}).get("test", {}).get("mAP")
        t["mAP"], t["mAP sumber"] = r, ("riset" if r is not None else None)
    return t


@app.api_route("/hasil", methods=["GET", "HEAD"], response_class=HTMLResponse)
def hasil(request: Request, subset: str = "bloodmnist", skenario: str | None = None,
          metrik: str = "ACC@1"):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    if metrik not in METRIK_LABEL:
        metrik = "ACC@1"
    sk = skenario if skenario in D.skenario_semua(sub) else ("s2" if "s2" in D.skenario_semua(sub)
                                                            else D.skenario_semua(sub)[0])
    baris = []
    for m in D.METODE:
        s = D.sel(sub, m, sk)
        if s is None:
            continue
        nilai = uji_lengkap(sub, m, sk).get(metrik)
        if nilai is None:
            continue
        baris.append({"metode": m, "nilai": nilai,
                      "ci": s["test"].get(f"{metrik} CI95")})
    mahbod = D.metrik()["mahbod_dkk"]
    ref = {"conch": nilai_mahbod("CONCH", sub, metrik), "uni": nilai_mahbod("UNI", sub, metrik)}
    tabel = []
    for m in D.METODE:
        s = D.sel(sub, m, sk)
        if s is None:
            continue
        tabel.append({"metode": m, "test": uji_lengkap(sub, m, sk)})
    m3 = D.sel(sub, "model3_fusi_rerank", sk)
    m4 = D.sel(sub, "model4_fusi_hsv", "s2") if "s2" in D.skenario_semua(sub) else None
    kartu = {"m3": m3, "m4": m4}
    if m3:
        pk = m3["test"]["ACC@1 per kelas"]
        lemah = min(range(len(pk)), key=lambda i: pk[i])
        kartu["lemah"] = (lemah, pk[lemah])
        K = None
        kp = os.path.join(D.DB, sub, f"konfusi_model3_fusi_rerank_{sk}.npy")
        if os.path.exists(kp):
            import numpy as np
            K = np.load(kp)
            j = int(max((x for x in range(len(pk)) if x != lemah), key=lambda x: K[lemah, x]))
            kartu["konfusi"] = (j, int(K[lemah, j]), int(K[lemah].sum()))
    if m4 and m3:
        t3, t4 = uji_lengkap(sub, "model3_fusi_rerank", "s2"), uji_lengkap(sub, "model4_fusi_hsv", "s2")
        kartu["m3s2"], kartu["m4s2"] = t3, t4
        kartu["delta"] = [t4[k] - t3[k] if t4.get(k) is not None and t3.get(k) is not None else None
                          for k in ("ACC@1", "mAP")]
    return tpl.TemplateResponse(request, "hasil.html", konteks(
        request, "hasil", subset=sub, sk=sk, skenario_semua=D.skenario_semua(sub),
        metrik=metrik, metrik_label=METRIK_LABEL, sken_label=SCEN_LABEL, sken_panjang=SCEN_PANJANG,
        baris=baris, ref=ref, tabel=tabel, kartu=kartu, mahbod=mahbod))


@app.exception_handler(404)
def tidak_ada(request: Request, exc):
    return tpl.TemplateResponse(request, "galat.html", konteks(request, "", subset="bloodmnist",
                                                       kode=404, pesan="Halaman tidak ditemukan."),
                                status_code=404)

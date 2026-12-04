"""Aplikasi FastAPI dashboard.

Jalankan:  uvicorn main:app --host 127.0.0.1 --port 8000   (dari folder dashboard/)
"""
import io
import os

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import data as D
from app import cari
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="Dashboard Temu Kembali Citra Medis")
app.mount("/statik", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="statik")
tpl = Jinja2Templates(directory=os.path.join(BASE, "app", "templat"))

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; font-src 'self'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")


@app.middleware("http")
async def kepala_keamanan(request: Request, call_next):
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
        "subset_nama": SUB_LABEL.get(sub, sub), "tersedia": D.tersedia(),
        "metode_label": D.metrik()["metode"], "metode_urut": D.METODE,
        "kelas": D.kelas(sub), "kode": D.kode_kelas(sub),
        "fmt": D.format_angka, "persen": D.persen, "Q": request.query_params,
        "url_ubin": ubin_url, "sel": D.sel, "n_train": D.meta(sub)["n"]["train"],
        "n_test": D.meta(sub)["n"]["test"], "contoh_data": D.contoh(sub),
    }
    ctx.update(kw)
    return ctx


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
@app.api_route("/sehat", methods=["GET", "HEAD"], response_class=PlainTextResponse)
def kesehatan():
    return PlainTextResponse("ok")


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
        K = None
        kp = os.path.join(D.DB, path, "konfusi_model3_fusi_rerank_s2.npy")
        if os.path.exists(kp):
            K = __import__("numpy").load(kp)
        if K is not None:
            for a in dua_terlemah:
                b = int(max((j for j in range(len(per_kelas)) if j != a), key=lambda j: K[a, j]))
                pasangan = (a, b, int(K[a, b]))
                break
    klaim = {
        "acc_blood": acc.get("model3_fusi_rerank"),
        "uni": mahbod.get("uni", {}).get("ACC@1"),
        "conch": mahbod.get("conch", {}).get("ACC@1"),
        "path_acc": p3["test"]["ACC@1"] if p3 else None,
    }
    klaim["setara_uni"] = abs(klaim["acc_blood"] - klaim["uni"]) <= 1.0 if klaim["uni"] else None
    klaim["di_bawah_conch"] = klaim["path_acc"] < klaim["conch"] if klaim["conch"] else None
    baris_g1 = [{"metode": m, "nilai": acc[m], "ci": D.sel(sub, m, "s2")["test"].get("ACC@1 CI95")}
                for m in D.METODE if m in acc]
    baris_g3 = [{"metode": m, "s1": a, "s2": b} for m, (a, b) in dumbbell.items()]
    ref = {"conch": mahbod.get("conch", {}).get("ACC@1"), "uni": mahbod.get("uni", {}).get("ACC@1")}
    return tpl.TemplateResponse(request, "beranda.html", konteks(
        request, "beranda", subset=sub, acc=acc, mahbod=mahbod, contoh=contoh, q=q,
        idx3=idx3, sim3=sim3, yg=yg, yq=int(yq), dumbbell=dumbbell, path=path,
        path_label=SUB_LABEL[path], per_kelas=per_kelas, kelas_path=kelas_path,
        urut=(urut if p3 else None),
        dua_terlemah=(dua_terlemah if p3 else None), pasangan=pasangan, klaim=klaim, p3=p3, ref=ref,
        baris_g1=baris_g1, baris_g3=baris_g3, qr=qr_tautan(request), label_asli=D.kelas(sub)[int(yq)]))


@app.api_route("/coba", methods=["GET", "HEAD"], response_class=HTMLResponse)
def coba(request: Request, subset: str = "bloodmnist", q: str | None = None,
         metode: str = "model3_fusi_rerank", n: int = 10):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    if metode not in D.METODE or D.sel(sub, metode, "s2") is None:
        metode = "model3_fusi_rerank"
    n = max(1, min(int(n), 10))
    qq = kueri_uji(sub, q)
    hasil = cari.hasil_tersimpan(sub, metode, "s2", qq, n)
    ctx = konteks(request, "coba", subset=sub, q=qq, metode=metode, n=n,
                  hasil=hasil, url_ubin=ubin_url, ambang=D.ambang_ood(sub),
                  kepercayaan=cari.kepercayaan(float(hasil[1][0]), D.ambang_ood(sub).get(metode)),
                  label_asli=D.kelas(sub)[int(D.label(sub, "test")[qq])], yq=int(D.label(sub, "test")[qq]),
                  yg=D.label(sub, "train"), y_test=D.label(sub, "test"),
                  contoh=D.contoh(sub))
    return tpl.TemplateResponse(request, "coba.html", ctx)


@app.get("/coba/isi", response_class=HTMLResponse)
def coba_isi(request: Request, subset: str = "bloodmnist", q: str | None = None,
             metode: str = "model3_fusi_rerank", n: int = 10):
    sub = subset if subset in D.tersedia() else "bloodmnist"
    if metode not in D.METODE or D.sel(sub, metode, "s2") is None:
        metode = "model3_fusi_rerank"
    n = max(1, min(int(n), 10))
    qq = kueri_uji(sub, q)
    hasil = cari.hasil_tersimpan(sub, metode, "s2", qq, n)
    return tpl.TemplateResponse(request, "kartu_hasil.html", konteks(
        request, "coba", subset=sub, q=qq, metode=metode, n=n, hasil=hasil, url_ubin=ubin_url,
        kepercayaan=cari.kepercayaan(float(hasil[1][0]), D.ambang_ood(sub).get(metode)),
        label_asli=D.kelas(sub)[int(D.label(sub, "test")[qq])], yq=int(D.label(sub, "test")[qq]),
        yg=D.label(sub, "train"), y_test=D.label(sub, "test"), mode="uji"))


@app.post("/coba/unggah", response_class=HTMLResponse)
def coba_unggah(request: Request, berkas: UploadFile, subset: str = "bloodmnist",
                metode: str = "model3_fusi_rerank", n: int = 5):
    from app import inferensi

    sub = subset if subset in D.tersedia() else "bloodmnist"
    n = max(1, min(int(n), 10))
    try:
        data = berkas.file.read(5_000_001)
        im = inferensi.buka_berkas(data)
        baku = inferensi.siapkan_baku(im, sub)
        vek = inferensi.fitur_untuk(sub, baku)
    except inferensi.GambarDitolak as e:
        return tpl.TemplateResponse(request, "kartu_galat.html",
                                    konteks(request, "coba", subset=sub, pesan=str(e)), status_code=422)
    except inferensi.BobotTidakAda:
        return tpl.TemplateResponse(request, "kartu_galat.html", konteks(
            request, "coba", subset=sub,
            pesan="Model belum tersedia di server ini. Jalankan skrip/unduh_bobot.py lebih dulu."), status_code=503)
    except Exception:
        return tpl.TemplateResponse(request, "kartu_galat.html", konteks(
            request, "coba", subset=sub,
            pesan="Server sedang sibuk menghitung. Coba lagi sebentar lagi."), status_code=503)
    hasil = {}
    for m in D.METODE:
        if D.sel(sub, m, "s2") is None:
            continue
        try:
            hasil[m] = cari.skor_langsung(sub, m, vek, k=n)
        except (FileNotFoundError, KeyError):
            continue
    if not hasil:
        return tpl.TemplateResponse(request, "kartu_galat.html", conftest_galat(request, sub),
                                    status_code=503)
    metode = metode if metode in hasil else next(iter(hasil))
    amb = D.ambang_ood(sub).get(metode)
    return tpl.TemplateResponse(request, "kartu_hasil.html", konteks(
        request, "coba", subset=sub, metode=metode, n=n, hasil=hasil[metode], url_ubin=ubin_url,
        kepercayaan=cari.kepercayaan(float(hasil[metode][1][0]), amb), label_asli=None, yq=None,
        mode="unggah", semua=hasil, yg=D.label(sub, "train"), y_test=None))


def conftest_galat(request, sub):
    return konteks(request, "coba", subset=sub,
                   pesan="Model belum tersedia di server ini. Jalankan skrip/unduh_bobot.py lebih dulu.")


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
    return tpl.TemplateResponse(request, "bandingkan.html", konteks(
        request, "bandingkan", subset=sub, q=qq, baris=baris, url_ubin=ubin_url,
        yq=yq, kelas_kueri=D.kelas(sub)[yq], yg=D.label(sub, "train")))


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
            label = "baru"
        baris3.append({"idx": v, "label": label, "r2": r2, "lama": lama, "baru": True if lama is None else False})
    yq = int(D.label(sub, "test")[qq])
    return tpl.TemplateResponse(request, "rerank.html", konteks(
        request, "rerank", subset=sub, q=qq, i2=i2, s2=s2, baris3=baris3, url_ubin=ubin_url,
        yq=yq, kelas_kueri=D.kelas(sub)[yq], pr_tersedia=pr is not None, yg=D.label(sub, "train")))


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
        nilai = s["test"].get(metrik)
        if nilai is None and metrik not in ("mAP", "mMV@5"):
            continue
        baris.append({"metode": m, "nilai": nilai,
                      "ci": s["test"].get(f"{metrik} CI95")})
    mahbod = D.metrik()["mahbod_dkk"]
    ref = {"conch": (mahbod.get("conch") or {}).get(metrik),
           "uni": (mahbod.get("uni") or {}).get(metrik)}
    tabel = []
    for m in D.METODE:
        s = D.sel(sub, m, sk)
        if s is None:
            continue
        tabel.append({"metode": m, "test": s["test"]})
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
    if m4:
        dm = ([m4["test"].get(k) - m3["test"].get(k)
               if m4["test"].get(k) is not None and m3["test"].get(k) is not None else None
               for k in ("ACC@1", "mAP")] if m3 else None)
        kartu["delta"] = dm
    return tpl.TemplateResponse(request, "hasil.html", konteks(
        request, "hasil", subset=sub, sk=sk, skenario_semua=D.skenario_semua(sub),
        metrik=metrik, metrik_label=METRIK_LABEL, sken_label=SCEN_LABEL, sken_panjang=SCEN_PANJANG,
        baris=baris, ref=ref, tabel=tabel, kartu=kartu, mahbod=mahbod))


@app.exception_handler(404)
def tidak_ada(request: Request, exc):
    return tpl.TemplateResponse(request, "galat.html", konteks(request, "", subset="bloodmnist",
                                                       kode=404, pesan="Halaman tidak ditemukan."),
                                status_code=404)

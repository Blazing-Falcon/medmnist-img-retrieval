"""Bangun Rekap_Eksperimen_MedMNIST.xlsx dari JSON hasil eksperimen di repo.

Jalankan dari akar repo:  python rekap/buat_rekap.py
Sumber angka: eksperimen/lokal/hasil/ (run lokal RTX 3050, notebook 01 sampai 12)
dan eksperimen/hasil/ (run Colab). Kolom turunan (selisih, posisi IK,
signifikansi, jarak warna) ditulis sebagai rumus Excel.
"""
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

AKAR = Path(__file__).resolve().parents[1]
LOKAL = AKAR / "eksperimen/lokal/hasil"
T08 = LOKAL / "tahap08"
COLAB = AKAR / "eksperimen/hasil"
KELUARAN = AKAR / "rekap/Rekap_Eksperimen_MedMNIST.xlsx"

SUBSET = {"bloodmnist": "BloodMNIST", "pathmnist": "PathMNIST"}
METODE = [
    ("klasik", "Klasik"),
    ("densenet121", "DenseNet121"),
    ("biomedclip", "BiomedCLIP"),
    ("model1_dinov2", "Model 1 (DINOv2)"),
    ("model2_fusi", "Model 2 (fusi)"),
    ("model3_fusi_rerank", "Model 3 (fusi + DBA, αQE)"),
]
NAMA_METODE = dict(METODE)
COLAB_METODE = {
    "densenet121": "DenseNet121",
    "biomedclip": "BiomedCLIP",
    "model1_dinov2": "Model 1 (DINOv2)",
    "model2_fusi": "Model 2 (fusi)",
    "model3_fusi_rerank": "Model 3 (fusi + DBA, aQE)",
}
SEL = [(s, k) for s in SUBSET for k in ("s1", "s2", "s3")] + [("pathmnist", "s3m")]
KODE_SK = {"s1": "S1", "s2": "S2", "s3": "S3", "s3m": "S3m"}
KELAS = {
    "bloodmnist": ["Basofil", "Eosinofil", "Eritroblas", "Granulosit imatur", "Limfosit",
                   "Monosit", "Neutrofil", "Trombosit"],
    "pathmnist": ["Adiposa", "Latar belakang", "Debris", "Limfosit", "Mukus", "Otot polos",
                  "Mukosa kolon normal", "Stroma terkait kanker", "Epitel adenokarsinoma"],
}
METRIK_TEST = ["ACC@1", "ACC@3", "ACC@5", "mMV@5", "mAP@5", "P@1", "P@5", "P@10", "mAP", "ACC@1 makro"]
JUDUL_METRIK = {m: m for m in METRIK_TEST}
JUDUL_METRIK["mAP"] = "mAP penuh"

# Angka Mahbod dkk. (2025), tabel suplemen makalah.
MAHBOD = [
    ("DenseNet121", {"bloodmnist": (87.43, 89.82, 84.41), "pathmnist": (87.23, 87.52, 84.19)}),
    ("BiomedCLIP", {"bloodmnist": (93.15, 93.89, 91.49), "pathmnist": (93.92, 94.21, 92.34)}),
    ("CONCH", {"bloodmnist": (95.16, 95.64, 93.92), "pathmnist": (95.73, 95.43, 94.96)}),
    ("UNI", {"bloodmnist": (97.05, 96.90, 96.78), "pathmnist": (96.61, 96.71, 96.36)}),
]

# ---------- gaya ----------
FONT = "Arial"
F_BIASA = Font(name=FONT, size=10)
F_TEBAL = Font(name=FONT, size=10, bold=True)
F_JUDUL = Font(name=FONT, size=14, bold=True)
F_SUB = Font(name=FONT, size=11, bold=True)
F_KEPALA = Font(name=FONT, size=10, bold=True, color="FFFFFF")
F_CATATAN = Font(name=FONT, size=9, italic=True, color="555555")
ISI_KEPALA = PatternFill("solid", fgColor="1F4E79")
ISI_USULAN = PatternFill("solid", fgColor="E2EFDA")
ISI_LANJUT = PatternFill("solid", fgColor="FFF2CC")
GARIS = Side(style="thin", color="BFBFBF")
BINGKAI = Border(left=GARIS, right=GARIS, top=GARIS, bottom=GARIS)
F2 = "0.00"
FP = "0.0000;-0.0000"
FE = "0.0E+00"


def baca(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lokal(metode, subset, sk):
    return baca(LOKAL / f"{metode}_{subset}_{sk}.json")


def teks_param(metode, d):
    p = d.get("parameter", {}) or {}
    if metode == "klasik":
        return p.get("deskriptor", "")
    if metode in ("model1_dinov2", "model2_fusi"):
        return f"token {p['token']}"
    if metode == "model3_fusi_rerank":
        return f"k={p['k']}, α={p['alpha']}, token {p['token']}"
    return ""


class Lembar:
    """Penulis tabel sederhana di satu worksheet."""

    def __init__(self, wb, nama, judul, keterangan=None):
        self.ws = wb.create_sheet(nama)
        self.ws.sheet_view.showGridLines = False
        self.ws["A1"] = judul
        self.ws["A1"].font = F_JUDUL
        self.baris = 2
        if keterangan:
            for t in keterangan if isinstance(keterangan, list) else [keterangan]:
                self.catatan(t)
        self.baris += 1

    def catatan(self, teks):
        c = self.ws.cell(self.baris, 1, teks)
        c.font = F_CATATAN
        self.baris += 1

    def subjudul(self, teks):
        c = self.ws.cell(self.baris, 1, teks)
        c.font = F_SUB
        self.baris += 1

    def tabel(self, kepala, baris, format_kolom=None, sorot=None, kol_awal=1):
        """Tulis tabel; kembalikan nomor baris data pertama dan terakhir."""
        format_kolom = format_kolom or {}
        ws = self.ws
        for j, h in enumerate(kepala):
            c = ws.cell(self.baris, kol_awal + j, h)
            c.font, c.fill, c.border = F_KEPALA, ISI_KEPALA, BINGKAI
            c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        self.baris += 1
        pertama = self.baris
        for i, r in enumerate(baris):
            isi = sorot(i, r) if sorot else None
            for j, v in enumerate(r):
                c = ws.cell(self.baris, kol_awal + j, v)
                c.font, c.border = F_BIASA, BINGKAI
                if isi is not None:
                    c.fill = isi
                    c.font = F_TEBAL if isi is ISI_USULAN else F_BIASA
                fmt = format_kolom.get(j)
                if fmt == "p":
                    fmt = FE if isinstance(v, (int, float)) and v < 1e-3 else FP
                if fmt and (isinstance(v, (int, float)) or (isinstance(v, str) and v.startswith("="))):
                    c.number_format = fmt
            self.baris += 1
        terakhir = self.baris - 1
        self.baris += 1
        return pertama, terakhir

    def lebar(self, daftar):
        for j, w in enumerate(daftar, start=1):
            self.ws.column_dimensions[get_column_letter(j)].width = w


def kunci(subset, sk, nama):
    return f"{SUBSET[subset]}|{KODE_SK[sk]}|{nama}"


def adalah_usulan(subset, sk, metode):
    return sk == "s2" and metode == "model3_fusi_rerank"


def main():
    wb = Workbook()
    wb.remove(wb.active)
    data = {(m, s, k): lokal(m, s, k) for s, k in SEL for m, _ in METODE}

    # ---------- 1. Ringkasan ----------
    rg = Lembar(wb, "Ringkasan", "Rekap Eksperimen Temu Kembali Citra Medis Zero-Shot pada MedMNIST+")
    ws0 = rg.ws

    # ---------- 2. Hasil Test ----------
    ht = Lembar(wb, "Hasil Test", "Hasil pengujian seluruh sel pada data test (%)", [
        "Galeri = train, kueri = test, dipakai sekali per konfigurasi. Baris hijau tebal = model usulan (Model 3 S2), dipilih dengan ACC@1 validasi.",
        "S3m (PathMNIST) adalah analisis lanjutan (Macenko berpengaman, notebook 09), di luar grid 36 sel dan tidak dipakai memilih model usulan.",
        "Sumber: eksperimen/lokal/hasil/<metode>_<subset>_<skenario>.json (run lokal RTX 3050).",
    ])
    kepala = ["Kunci", "Subset", "Skenario", "Metode", "Parameter terpilih"] + \
        [JUDUL_METRIK[m] for m in METRIK_TEST] + ["IK 95% ACC@1 bawah", "IK 95% ACC@1 atas",
                                                   "IK 95% mAP penuh bawah", "IK 95% mAP penuh atas", "Model usulan"]
    baris, tanda = [], []
    for s, k in SEL:
        for m, nama in METODE:
            d = data[(m, s, k)]
            t = d["test"]
            baris.append([kunci(s, k, nama), SUBSET[s], KODE_SK[k], nama, teks_param(m, d)] +
                         [t[x] for x in METRIK_TEST] + list(t["ACC@1 CI95"]) + list(t["mAP CI95"]) +
                         ["Ya" if adalah_usulan(s, k, m) else ""])
            tanda.append(adalah_usulan(s, k, m))
    fmt = {j: F2 for j in range(5, 19)}
    ht_awal, ht_akhir = ht.tabel(kepala, baris, fmt, sorot=lambda i, r: ISI_USULAN if tanda[i] else (ISI_LANJUT if r[2] == "S3m" else None))
    ht.lebar([8, 12, 9, 26, 24] + [9] * 10 + [11] * 4 + [9])
    ht.ws.column_dimensions["A"].hidden = True
    ht.ws.freeze_panes = ht.ws.cell(ht_awal, 6)
    BARIS_TEST = {r[0]: ht_awal + i for i, r in enumerate(baris)}

    # ---------- 3. Hasil Validasi ----------
    hv = Lembar(wb, "Hasil Validasi", "Hasil pada data validasi (%) untuk pemilihan parameter dan model usulan", [
        "Kueri = validasi, galeri = train. Aturan pilih: ACC@1 validasi tertinggi, seri dipecah dengan mAP penuh validasi.",
        "Kolom selisih (rumus) = ACC@1 validasi dikurangi ACC@1 test pada lembar Hasil Test.",
    ])
    metrik_val = [x for x in METRIK_TEST]
    kepala = ["Kunci", "Subset", "Skenario", "Metode", "Parameter terpilih"] + \
        [JUDUL_METRIK[m] for m in metrik_val] + ["Selisih ACC@1 val − test", "Model usulan"]
    baris = []
    for s, k in SEL:
        for m, nama in METODE:
            d = data[(m, s, k)]
            v = d["val"]
            r = BARIS_TEST[kunci(s, k, nama)]
            baris.append([kunci(s, k, nama), SUBSET[s], KODE_SK[k], nama, teks_param(m, d)] +
                         [v.get(x) for x in metrik_val] + [f"=F{{r}}-'Hasil Test'!F{r}",
                                                            "Ya" if adalah_usulan(s, k, m) else ""])
    hv_awal = hv.baris + 1
    for i, r in enumerate(baris):
        r[-2] = r[-2].replace("{r}", str(hv_awal + i))
    fmt = {j: F2 for j in range(5, 16)}
    hv_awal, hv_akhir = hv.tabel(kepala, baris, fmt, sorot=lambda i, r: ISI_USULAN if r[-1] == "Ya" else (ISI_LANJUT if r[2] == "S3m" else None))
    hv.lebar([8, 12, 9, 26, 24] + [9] * 10 + [12, 9])
    hv.ws.column_dimensions["A"].hidden = True
    hv.ws.freeze_panes = hv.ws.cell(hv_awal, 6)
    BARIS_VAL = {r[0]: hv_awal + i for i, r in enumerate(baris)}

    # ---------- 4. Pemilihan Model ----------
    pm = Lembar(wb, "Pemilihan Model", "Pemilihan model usulan dengan ACC@1 validasi (%)", [
        "Nilai diambil dengan rumus SUMIFS dari lembar Hasil Validasi dan Hasil Test.",
        "Model usulan = konfigurasi Model 1 sampai 3 dengan ACC@1 validasi tertinggi di S1 sampai S3; seri dipecah mAP penuh validasi.",
    ])
    sk_utama = ["s1", "s2", "s3"]

    def tabel_pivot(lembar_sumber, kol, judul):
        pm.subjudul(judul)
        kepala = ["Metode"] + [f"{SUBSET[s]} {KODE_SK[k]}" for s in SUBSET for k in sk_utama]
        baris = []
        for m, nama in METODE:
            r = [nama]
            for s in SUBSET:
                for k in sk_utama:
                    r.append(f"=SUMIFS('{lembar_sumber}'!${kol}:${kol},'{lembar_sumber}'!$B:$B,\"{SUBSET[s]}\","
                             f"'{lembar_sumber}'!$C:$C,\"{KODE_SK[k]}\",'{lembar_sumber}'!$D:$D,\"{nama}\")")
            baris.append(r)
        a, b = pm.tabel(kepala, baris, {j: F2 for j in range(1, 7)},
                        sorot=lambda i, r: ISI_USULAN if r[0].startswith("Model 3") else None)
        return a, b

    va, vb = tabel_pivot("Hasil Validasi", "F", "ACC@1 validasi")
    pm.subjudul("Nilai tertinggi Model 1 sampai 3 per subset (rumus)")
    rb = va + 3  # baris Model 1 pada tabel di atas
    baris = []
    for s_i, s in enumerate(SUBSET):
        kol = [get_column_letter(2 + 3 * s_i + j) for j in range(3)]
        rentang = ",".join(f"{c}{rb}:{c}{rb + 2}" for c in kol)
        baris.append([SUBSET[s], f"=MAX({rentang})", "Model 3 S2",
                      "Unggul jelas" if s == "bloodmnist" else
                      "Seri dengan Model 2 S2 (9.901 dari 10.004 kueri benar); Model 3 menang lewat mAP penuh val 75,73 lawan 71,74"])
    pm.tabel(["Subset", "ACC@1 val tertinggi", "Terpilih", "Catatan"], baris, {1: F2})
    tabel_pivot("Hasil Test", "F", "ACC@1 test pada sel yang sama (dilihat setelah pemilihan)")
    m2 = data[("model2_fusi", "pathmnist", "s2")]["val"]["mAP"]
    m3 = data[("model3_fusi_rerank", "pathmnist", "s2")]["val"]["mAP"]
    pm.catatan(f"Pemecah seri PathMNIST S2: mAP penuh validasi Model 3 {m3:.2f}, Model 2 {m2:.2f} (lembar Hasil Validasi).")
    pm.lebar([30, 16, 16, 16, 16, 16, 16])

    # ---------- 5. Grid k-α Validasi ----------
    gk = Lembar(wb, "Grid k-α Validasi", "Grid re-ranking DBA + αQE pada data validasi (%)", [
        "k ∈ {2, 5, 10, 20}, α ∈ {1, 3, 5}; dipilih dengan ACC@1 validasi, seri dipecah mAP penuh validasi.",
        "Sumber: kunci 'grid validasi Model 3' dan 'grid validasi DINOv2 + re-ranking' pada JSON Model 3 lokal.",
    ])
    for kunci_grid, nama_grid, kunci_par in [("grid validasi Model 3", "Model 3 (fusi + DBA, αQE)", "parameter"),
                                             ("grid validasi DINOv2 + re-ranking", "Ablasi DINOv2 + DBA, αQE",
                                              "parameter ablasi DINOv2 + DBA, aQE")]:
        gk.subjudul(nama_grid)
        baris = []
        for s, k in SEL:
            d = data[("model3_fusi_rerank", s, k)]
            par = d[kunci_par]
            for kk, v in d[kunci_grid].items():
                mk = re.match(r"k=(\d+),a=(\d+)", kk)
                kv, av = int(mk.group(1)), int(mk.group(2))
                baris.append([SUBSET[s], KODE_SK[k], kv, av, v["ACC@1"], v["mAP"],
                              "Ya" if (kv == par["k"] and av == par["alpha"]) else ""])
        gk.tabel(["Subset", "Skenario", "k", "α", "ACC@1 val", "mAP penuh val", "Terpilih"], baris,
                 {4: F2, 5: F2}, sorot=lambda i, r: ISI_USULAN if r[-1] == "Ya" else None)
    gk.lebar([12, 10, 6, 6, 12, 14, 10])

    # ---------- 6. Ablasi ----------
    ab = Lembar(wb, "Ablasi", "Ablasi komponen dan varian deskriptor (%)", [
        "Varian dihitung pada test dengan parameter yang dipilih di validasi. Kolom selisih = varian dikurangi Model 3 pada sel yang sama (rumus).",
    ])
    ab.subjudul("Komponen Model 3 (test)")
    nama_var = {"Model 3 (fusi + DBA, aQE)": "Model 3 (fusi + DBA, αQE)", "Ablasi: fusi + aQE saja": "Fusi + αQE saja",
                "Ablasi: fusi + DBA saja": "Fusi + DBA saja", "Ablasi: DINOv2 + DBA, aQE": "DINOv2 + DBA, αQE"}
    baris = []
    awal = ab.baris + 1
    for s, k in SEL:
        d = data[("model3_fusi_rerank", s, k)]
        r_m3 = awal + len(baris)
        for kv, nm in nama_var.items():
            t = d["varian"][kv]["test"]
            r_ini = awal + len(baris)
            baris.append([SUBSET[s], KODE_SK[k], nm, t["ACC@1"], t["mMV@5"], t["mAP@5"], t["P@10"], t["mAP"],
                          f"=D{r_ini}-D{r_m3}", f"=H{r_ini}-H{r_m3}"])
    ab.tabel(["Subset", "Skenario", "Konfigurasi", "ACC@1", "mMV@5", "mAP@5", "P@10", "mAP penuh",
              "Selisih ACC@1 thd Model 3", "Selisih mAP penuh thd Model 3"], baris, {j: F2 for j in range(3, 10)},
             sorot=lambda i, r: ISI_USULAN if (r[2].startswith("Model 3") and r[1] == "S2") else None)
    ab.subjudul("Token DINOv2 pada Model 1 (CLS lawan rata-rata patch)")
    baris = []
    for s, k in SEL:
        d = data[("model1_dinov2", s, k)]
        for tk in ("cls", "patchmean"):
            v = d["varian"][f"token {tk}"]
            baris.append([SUBSET[s], KODE_SK[k], tk, v["val"]["ACC@1"], v["val"]["mAP"], v["test"]["ACC@1"],
                          v["test"]["mAP"], "Ya" if d["parameter"]["token"] == tk else ""])
    ab.tabel(["Subset", "Skenario", "Token", "ACC@1 val", "mAP penuh val", "ACC@1 test", "mAP penuh test", "Terpilih"],
             baris, {j: F2 for j in range(3, 7)}, sorot=lambda i, r: ISI_USULAN if r[-1] == "Ya" else None)
    ab.subjudul("Deskriptor klasik (HSV, LBP, GLCM, gabungan)")
    ab.catatan("S2 klasik sama dengan S1: HSV dan GLCM invarian dihedral, LBP berubah paling banyak 0,1% (cek_lingkungan.json).")
    baris = []
    for s, k in [("bloodmnist", "s1"), ("bloodmnist", "s3"), ("pathmnist", "s1"), ("pathmnist", "s3"), ("pathmnist", "s3m")]:
        d = data[("klasik", s, k)]
        for nm, v in d["varian"].items():
            baris.append([SUBSET[s], KODE_SK[k], nm, v["val"]["ACC@1"], v["test"]["ACC@1"], v["test"]["mMV@5"],
                          v["test"]["mAP"], "Ya" if d["parameter"]["deskriptor"] == nm else ""])
    ab.tabel(["Subset", "Skenario", "Deskriptor", "ACC@1 val", "ACC@1 test", "mMV@5 test", "mAP penuh test", "Terpilih"],
             baris, {j: F2 for j in range(3, 7)}, sorot=lambda i, r: ISI_USULAN if r[-1] == "Ya" else None)
    ab.lebar([12, 10, 28, 11, 11, 11, 11, 11, 14, 14])

    # ---------- 7. ACC@1 per Kelas ----------
    pk = Lembar(wb, "ACC@1 per Kelas", "ACC@1 per kelas pada data test (%)", [
        "Kolom terakhir = rata-rata makro (rumus AVERAGE atas kolom kelas). Nilai rumus sama dengan 'ACC@1 makro' pada Hasil Test.",
        "Jumlah kueri test per kelas pada split test resmi MedMNIST+.",
    ])
    n_kelas = baca(T08 / "model4_per_kelas.json")
    for s in SUBSET:
        pk.subjudul(SUBSET[s])
        kelas = KELAS[s]
        n = [v["n"] for v in n_kelas[s].values()]
        kepala = ["Skenario", "Metode"] + kelas + ["Rata-rata makro"]
        baris = [["", "Jumlah kueri test"] + n + [""]]
        awal = pk.baris + 1
        for (ss, k) in SEL:
            if ss != s:
                continue
            for m, nama in METODE:
                r = awal + len(baris)
                pkl = data[(m, s, k)]["test"]["ACC@1 per kelas"]
                baris.append([KODE_SK[k], nama] + pkl +
                             [f"=AVERAGE(C{r}:{get_column_letter(2 + len(kelas))}{r})"])
        pk.tabel(kepala, baris, {j: F2 for j in range(2, 3 + len(kelas))},
                 sorot=lambda i, r: ISI_USULAN if (r[0] == "S2" and r[1].startswith("Model 3")) else None)
    pk.lebar([10, 26] + [12] * 10)

    # ---------- 8. Uji Statistik ----------
    us = Lembar(wb, "Uji Statistik", "Uji McNemar ACC@1 dan interval kepercayaan bootstrap", [
        "McNemar eksak pada kueri test yang sama; b = Model 3 benar dan pembanding salah, c = sebaliknya. Taraf signifikansi 0,05.",
        "IK 95% = persentil 2,5 dan 97,5 dari 1.000 resampel bootstrap atas kueri (rng 0). IK setiap sel ada di lembar Hasil Test.",
        "p = 0 berarti nilainya di bawah batas presisi angka komputer (sekitar 1e-300).",
    ])
    us.subjudul("Model 3 terhadap pembanding pada skenario yang sama")
    baris = []
    awal = us.baris + 1
    for s, k in SEL:
        mc = data[("model3_fusi_rerank", s, k)]["mcnemar ACC@1"]
        for m, nama in METODE[:-1]:
            v = mc[m]
            r = awal + len(baris)
            baris.append([SUBSET[s], KODE_SK[k], nama, v["usulan benar, pembanding salah"],
                          v["usulan salah, pembanding benar"], v["p"],
                          f'=IF(F{r}<0.05,"Ya","Tidak")',
                          f'=IF(D{r}>E{r},"Model 3 lebih tinggi",IF(D{r}<E{r},"Pembanding lebih tinggi","Sama"))'])
    us.tabel(["Subset", "Skenario", "Pembanding", "b (Model 3 benar saja)", "c (pembanding benar saja)", "p",
              "Signifikan (p < 0,05)", "Arah"], baris, {5: "p"},
             sorot=lambda i, r: ISI_USULAN if r[1] == "S2" else None)
    us.subjudul("Model 4 dan S3m (rincian di lembar Model 4 dan S3m Macenko)")
    baris = []
    awal = us.baris + 1
    for s in SUBSET:
        d = baca(LOKAL / f"model4_fusi_hsv_{s}_s2.json")
        pil = "fusi awal terpilih" if d["parameter"]["jenis"] == "awal" else "fusi akhir terpilih"
        for nm_uji, kk in [("Model 4 terhadap Model 3 S2", "mcnemar ACC@1 terhadap Model 3 S2"),
                           ("Model 4 terhadap klasik HSV", "mcnemar ACC@1 terhadap klasik HSV")]:
            v = d["varian"][pil][kk]
            r = awal + len(baris)
            baris.append([SUBSET[s], nm_uji, v["usulan benar, pembanding salah"], v["usulan salah, pembanding benar"],
                          v["p"], f'=IF(E{r}<0.05,"Ya","Tidak")'])
    s3m = baca(T08 / "s3_lawan_s3m.json")
    for nama_s3, v in s3m["metode"].items():
        for lawan in ("S3", "S2"):
            u = v[f"mcnemar S3m terhadap {lawan}"]
            r = awal + len(baris)
            baris.append(["PathMNIST", f"{nama_s3.replace('Klasik (HSV/LBP/GLCM)', 'Klasik')}: S3m terhadap {lawan}",
                          u["usulan benar, pembanding salah"], u["usulan salah, pembanding benar"], u["p"],
                          f'=IF(E{r}<0.05,"Ya","Tidak")'])
    us.tabel(["Subset", "Uji", "b (pertama benar saja)", "c (kedua benar saja)", "p", "Signifikan (p < 0,05)"],
             baris, {4: "p"})
    us.lebar([12, 42, 14, 14, 12, 14, 22])

    # ---------- 9. Pembanding Mahbod ----------
    mb = Lembar(wb, "Pembanding Mahbod", "Perbandingan dengan Mahbod dkk. (2025) pada data test (%)", [
        "Angka DenseNet121, BiomedCLIP, CONCH, dan UNI dikutip dari tabel suplemen Mahbod dkk. (2025) (tidak dijalankan ulang, kecuali baris reproduksi).",
        "Posisi IK (rumus): letak nilai UNI atau CONCH terhadap IK 95% bootstrap model penelitian ini. Nilai pembanding berupa titik, sehingga uji berpasangan tidak mungkin.",
        "Model 4 = analisis lanjutan (notebook 10), tidak dipakai memilih model usulan.",
    ])
    kepala = ["Model", "Sumber", "Blood mAP@5", "Blood mMV@5", "Blood ACC@1", "Path mAP@5", "Path mMV@5", "Path ACC@1"]
    baris = [[nm, "Mahbod dkk. (2025)"] + list(v["bloodmnist"]) + list(v["pathmnist"]) for nm, v in MAHBOD]
    for m, nm in [("densenet121", "DenseNet121"), ("biomedclip", "BiomedCLIP")]:
        r = [nm, "Reproduksi, S1"]
        for s in SUBSET:
            t = data[(m, s, "s1")]["test"]
            r += [t["mAP@5"], t["mMV@5"], t["ACC@1"]]
        baris.append(r)
    r = ["Model usulan (Model 3 S2)", "Penelitian ini"]
    for s in SUBSET:
        t = data[("model3_fusi_rerank", s, "s2")]["test"]
        r += [t["mAP@5"], t["mMV@5"], t["ACC@1"]]
    baris.append(r)
    m4 = {s: baca(LOKAL / f"model4_fusi_hsv_{s}_s2.json") for s in SUBSET}
    ci4 = baca(T08 / "tabel4_ci.json")
    r = ["Model 4 (Model 3 S2 + HSV)", "Analisis lanjutan"]
    for s in SUBSET:
        t = m4[s]["test"]
        r += [t["mAP@5"], t["mMV@5"], t["ACC@1"]]
    baris.append(r)
    tb_awal, tb_akhir = mb.tabel(kepala, baris, {j: F2 for j in range(2, 8)},
                                 sorot=lambda i, r: ISI_USULAN if r[0].startswith("Model usulan") else (ISI_LANJUT if r[0].startswith("Model 4") else None))
    BR = {r[0] + "|" + r[1]: tb_awal + i for i, r in enumerate(baris)}
    r_uni, r_conch, r_bio = BR["UNI|Mahbod dkk. (2025)"], BR["CONCH|Mahbod dkk. (2025)"], BR["BiomedCLIP|Mahbod dkk. (2025)"]
    r_us = BR["Model usulan (Model 3 S2)|Penelitian ini"]
    r_m4 = BR["Model 4 (Model 3 S2 + HSV)|Analisis lanjutan"]

    mb.subjudul("Selisih terhadap pembanding (poin persen, rumus)")
    baris = []
    for nm_m, rr in [("Model usulan (Model 3 S2)", r_us), ("Model 4 (Model 3 S2 + HSV)", r_m4)]:
        for nm_p, rp in [("BiomedCLIP (Mahbod)", r_bio), ("CONCH (Mahbod)", r_conch), ("UNI (Mahbod)", r_uni)]:
            baris.append([nm_m, f"dikurangi {nm_p}"] + [f"={get_column_letter(c)}{rr}-{get_column_letter(c)}{rp}" for c in range(3, 9)])
    mb.tabel(kepala, baris, {j: F2 for j in range(2, 8)})

    mb.subjudul("IK 95% bootstrap dan posisi CONCH serta UNI")
    kunci_m4 = {s: next(k for k in ci4[s] if k.startswith("Model 4")) for s in SUBSET}
    baris = []
    awal = mb.baris + 1
    kol_metrik = {"mAP@5": 0, "mMV@5": 1, "ACC@1": 2}
    for s_i, s in enumerate(SUBSET):
        for nm_m, kk, rr in [("Model usulan (Model 3 S2)", "Model 3 S2", r_us), ("Model 4", kunci_m4[s], r_m4)]:
            for met, off in kol_metrik.items():
                c = get_column_letter(3 + 3 * s_i + off)
                lo, hi = ci4[s][kk][met]["CI95"]
                r = awal + len(baris)
                baris.append([SUBSET[s], nm_m, met, f"={c}{rr}", lo, hi,
                              f"={c}{r_conch}", f'=IF(G{r}<E{r},"di bawah IK",IF(G{r}>F{r},"di atas IK","di dalam IK"))',
                              f"={c}{r_uni}", f'=IF(I{r}<E{r},"di bawah IK",IF(I{r}>F{r},"di atas IK","di dalam IK"))'])
    mb.tabel(["Subset", "Model", "Metrik", "Nilai", "IK 95% bawah", "IK 95% atas", "CONCH (Mahbod)", "Posisi CONCH",
              "UNI (Mahbod)", "Posisi UNI"], baris, {3: F2, 4: F2, 5: F2, 6: F2, 8: F2})
    mb.lebar([28, 20, 12, 12, 12, 12, 12, 14, 12, 14])

    # ---------- 10. Model 4 ----------
    md = Lembar(wb, "Model 4", "Model 4: Model 3 S2 + histogram HSV (analisis lanjutan, notebook 10)", [
        "Status: analisis lanjutan. Gagasan HSV muncul setelah hasil test pembanding klasik terlihat; jenis fusi, w, k, α dipilih hanya dengan validasi dari 143 kandidat per subset.",
        "Fusi akhir: [√w · Model 3, √(1−w) · HSV]. Fusi awal: [√w · Model 2, √(1−w) · HSV], lalu DBA + αQE. w = 1 sama dengan Model 3.",
        "Sumber: eksperimen/lokal/hasil/model4_fusi_hsv_<subset>_s2.json dan tahap08/model4_*.json.",
    ])
    md.subjudul("Konfigurasi terpilih dan pembanding (test kecuali kolom val)")
    baris = []
    awal = md.baris + 1
    for s in SUBSET:
        d = m4[s]
        m3 = data[("model3_fusi_rerank", s, "s2")]
        r_m3 = awal + len(baris)
        t = m3["test"]
        baris.append([SUBSET[s], "Model 3 S2 (model usulan)", "k={}, α={}".format(m3["parameter"]["k"], m3["parameter"]["alpha"]),
                      m3["val"]["ACC@1"], t["ACC@1"], t["ACC@1 CI95"][0], t["ACC@1 CI95"][1], t["mMV@5"], t["mAP@5"],
                      t["P@10"], t["mAP"], t["ACC@1 makro"], "", ""])
        for nm_v in ("fusi awal terpilih", "fusi akhir terpilih"):
            v = d["varian"][nm_v]
            p = v["parameter"]
            par = f"{p['jenis']}, w={p['w']}" + (f", k={p['k']}, α={p['alpha']}" if p["k"] is not None else "")
            dipilih = p == d["parameter"]
            r = awal + len(baris)
            baris.append([SUBSET[s], ("Model 4: " if dipilih else "Kandidat: ") + nm_v, par, v["val"]["ACC@1"], v["test"]["ACC@1"],
                          v["test"]["ACC@1 CI95"][0], v["test"]["ACC@1 CI95"][1], v["test"]["mMV@5"], v["test"]["mAP@5"],
                          v["test"]["P@10"], v["test"]["mAP"], v["test"]["ACC@1 makro"], f"=E{r}-E{r_m3}", f"=K{r}-K{r_m3}"])
    md.tabel(["Subset", "Konfigurasi", "Parameter", "ACC@1 val", "ACC@1", "IK 95% ACC@1 bawah", "IK 95% ACC@1 atas",
              "mMV@5", "mAP@5", "P@10", "mAP penuh", "ACC@1 makro", "Selisih ACC@1 thd Model 3", "Selisih mAP penuh thd Model 3"],
             baris, {j: F2 for j in range(3, 14)},
             sorot=lambda i, r: ISI_LANJUT if r[1].startswith("Model 4") else (ISI_USULAN if r[1].startswith("Model 3") else None))
    md.subjudul("Selisih berpasangan Model 4 terhadap Model 3 S2 (IK 95% bootstrap berpasangan)")
    baris = []
    for s in SUBSET:
        d = m4[s]
        pil = "fusi awal terpilih" if d["parameter"]["jenis"] == "awal" else "fusi akhir terpilih"
        sp = d["varian"][pil]["selisih berpasangan terhadap Model 3 S2"]
        for met, nm in [("ACC@1", "ACC@1"), ("mAP", "mAP penuh")]:
            baris.append([SUBSET[s], nm, sp[met]["selisih"], sp[met]["CI95"][0], sp[met]["CI95"][1]])
    md.tabel(["Subset", "Metrik", "Selisih", "IK 95% bawah", "IK 95% atas"], baris, {2: F2, 3: F2, 4: F2})
    md.catatan("tahap08/ANALISIS_TAHAP08.md juga memuat selisih mAP@5 berpasangan: +0,90 (BloodMNIST) dan +1,31 (PathMNIST).")
    md.subjudul("Stabilitas pilihan: frekuensi terpilih pada 1.000 resampel bootstrap validasi (semua 143 kandidat)")
    baris = []
    for s in SUBSET:
        pil = baca(T08 / f"model4_pilihan_{s}.json")
        for kand, f in pil["model4"]["frekuensi terpilih pada 1000 bootstrap val"].items():
            baris.append([SUBSET[s], kand, f, "Ya" if kand == pil["model4"]["kandidat"] else ""])
    md.tabel(["Subset", "Kandidat", "Frekuensi dari 1.000", "Terpilih pada val asli"], baris,
             sorot=lambda i, r: ISI_LANJUT if r[-1] == "Ya" else None)
    md.catatan("Kandidat w = 1 (Model 3 tanpa HSV) terpilih 0 kali di kedua subset.")
    md.subjudul("ACC@1 per kelas test: Model 3 S2 lawan Model 4")
    baris = []
    awal = md.baris + 1
    for s in SUBSET:
        for nm_k, v in zip(KELAS[s], n_kelas[s].values()):
            r = awal + len(baris)
            baris.append([SUBSET[s], nm_k, v["n"], v["Model 3 S2"], v["Model 4"], f"=E{r}-D{r}"])
    md.tabel(["Subset", "Kelas", "Jumlah kueri", "Model 3 S2", "Model 4", "Selisih"], baris, {3: F2, 4: F2, 5: F2})
    md.subjudul("Kurva w pada val dan test (test dilihat setelah pemilihan, tidak dipakai memilih)")
    baris = []
    for s in SUBSET:
        kv = baca(T08 / f"model4_kurva_w_{s}.json")
        for jenis in ("akhir", "awal"):
            blok = kv[jenis]
            ket = jenis if jenis == "akhir" else f"awal (k={blok['k']}, α={blok['alpha']})"
            for w in blok["val"]:
                baris.append([SUBSET[s], ket, float(w), blok["val"][w]["ACC@1"], blok["val"][w]["mAP"],
                              blok["test"][w]["ACC@1"], blok["test"][w]["mAP"]])
    md.tabel(["Subset", "Jenis fusi", "w", "ACC@1 val", "mAP penuh val", "ACC@1 test", "mAP penuh test"], baris,
             {2: "0.0", 3: F2, 4: F2, 5: F2, 6: F2})
    md.lebar([12, 34, 26, 11, 11, 12, 12, 11, 11, 11, 11, 11, 14, 14])

    # ---------- 11. Model 4 Grid Val ----------
    mg = Lembar(wb, "Model 4 Grid Val", "Seluruh 143 kandidat Model 4 pada data validasi (%)", [
        "Sumber: tahap08/model4_grid_val_<subset>.json. Aturan pilih: ACC@1 val tertinggi, seri dipecah mAP penuh val.",
    ])
    for s in SUBSET:
        mg.subjudul(SUBSET[s])
        g = baca(T08 / f"model4_grid_val_{s}.json")
        pilih = baca(T08 / f"model4_pilihan_{s}.json")["model4"]["kandidat"]
        baris = []
        for kand, v in g.items():
            mm = re.match(r"(akhir|awal) w=([\d.]+)(?: k=(\d+) a=(\d+))?", kand)
            baris.append([mm.group(1), float(mm.group(2)), int(mm.group(3)) if mm.group(3) else "",
                          int(mm.group(4)) if mm.group(4) else "", v["ACC@1"], v["mAP"], "Ya" if kand == pilih else ""])
        mg.tabel(["Jenis fusi", "w", "k", "α", "ACC@1 val", "mAP penuh val", "Terpilih"], baris,
                 {1: "0.0", 4: F2, 5: F2}, sorot=lambda i, r: ISI_LANJUT if r[-1] == "Ya" else None)
    mg.lebar([12, 8, 6, 6, 12, 14, 10])

    # ---------- 12. S3m Macenko ----------
    sm = Lembar(wb, "S3m Macenko", "S3m: Macenko berpengaman pada PathMNIST (notebook 09)", [
        "Aturan pengaman: citra dibiarkan asli bila vektor noda punya komponen densitas optik negatif atau faktor skala ref/maxC di luar [0,5; 2]. Aturan tidak memakai label.",
        "Sumber: tahap08/cek_s3m.json dan tahap08/s3_lawan_s3m.json. S3m tetap di bawah S2 pada val untuk keenam metode, sehingga model usulan tidak berubah.",
    ])
    cek = baca(T08 / "cek_s3m.json")
    sm.subjudul("Status normalisasi per split")
    baris = []
    awal = sm.baris + 1
    for sp, v in cek["per split"].items():
        r = awal + len(baris)
        baris.append([sp, v["citra"], v["status 0 (dinormalisasi)"], v["status 1 (tanpa fit)"], v["status 2 (ditolak pengaman)"],
                      f"=E{r}/B{r}", v["beda > 80, S3"], v["beda > 80, S3m"], v["beda > 40, S3"], v["beda > 40, S3m"]])
    sm.tabel(["Split", "Citra", "Dinormalisasi", "Tanpa fit (< 50 piksel jaringan)", "Ditolak pengaman", "Proporsi ditolak",
              "Beda > 80, S3", "Beda > 80, S3m", "Beda > 40, S3", "Beda > 40, S3m"], baris, {1: "#,##0", 2: "#,##0", 5: "0.0%"})
    sm.subjudul("Citra ditolak pengaman per kelas")
    baris = [[kl] + [cek["per split"][sp]["status 2 per kelas"][kk] for sp in ("train", "val", "test")]
             for kl, kk in zip(KELAS["pathmnist"], cek["per split"]["train"]["status 2 per kelas"])]
    sm.tabel(["Kelas", "Train", "Val", "Test"], baris)
    sm.subjudul("ACC@1 S2, S3, S3m per metode (%)")
    baris = []
    awal = sm.baris + 1
    for nm, v in s3m["metode"].items():
        r = awal + len(baris)
        baris.append([nm.replace("Klasik (HSV/LBP/GLCM)", "Klasik"), v["s2 val ACC@1"], v["s3 val ACC@1"], v["s3m val ACC@1"],
                      v["s2 test ACC@1"], v["s3 test ACC@1"], v["s3m test ACC@1"],
                      v["s2 ACC@1 pada citra yang ditolak pengaman"], v["s3 ACC@1 pada citra yang ditolak pengaman"],
                      v["s3m ACC@1 pada citra yang ditolak pengaman"], v["s2 ACC@1 pada citra lain"], v["s3 ACC@1 pada citra lain"],
                      v["s3m ACC@1 pada citra lain"], f"=G{r}-F{r}", f"=G{r}-E{r}"])
    sm.tabel(["Metode", "Val S2", "Val S3", "Val S3m", "Test S2", "Test S3", "Test S3m",
              f"{s3m['citra test yang ditolak pengaman']} citra ditolak: S2", "Ditolak: S3", "Ditolak: S3m",
              "Citra lain: S2", "Citra lain: S3", "Citra lain: S3m", "Selisih test S3m − S3", "Selisih test S3m − S2"],
             baris, {j: F2 for j in range(1, 15)})
    sm.subjudul("ACC@1 test per kelas Model 3: S2, S3, S3m (%)")
    pkm = s3m["metode"]["Model 3 (fusi + DBA, αQE)"]["per kelas test ACC@1"]
    baris = [[kl, v["s2"], v["s3"], v["s3m"]] for kl, v in zip(KELAS["pathmnist"], pkm.values())]
    sm.tabel(["Kelas", "S2", "S3", "S3m"], baris, {1: F2, 2: F2, 3: F2})
    sm.lebar([28, 11, 11, 11, 11, 11, 11, 13, 11, 11, 11, 11, 11, 13, 13])

    # ---------- 13. Pergeseran Domain ----------
    pd_ = Lembar(wb, "Pergeseran Domain", "Pergeseran domain val ke test (notebook 11)", [
        "Kemiripan top-1 = kosinus kueri terhadap item galeri terdekat. AUROC = daya pisah kemiripan top-1 antara kueri benar dan salah.",
        "Jarak warna (rumus) = jarak Euclid rata-rata RGB per kelas antara train dan split lain, dirata-rata atas kelas. Sumber: tahap08/pergeseran_domain.json, statistik_warna.json.",
    ])
    dom = baca(T08 / "pergeseran_domain.json")
    pd_.subjudul("Kemiripan top-1")
    baris = []
    for s in SUBSET:
        for emb, v in dom[s]["top-1"].items():
            for sp in ("val", "test"):
                x = v[sp]
                baris.append([SUBSET[s], emb, sp, x["median top-1"], x["persentil 10"], x["persentil 90"], x["AUROC top-1 untuk benar"]])
    pd_.tabel(["Subset", "Embedding", "Split", "Median top-1", "Persentil 10", "Persentil 90", "AUROC top-1 kueri benar"],
              baris, {3: "0.0000", 4: "0.0000", 5: "0.0000", 6: "0.00"})
    pd_.subjudul("Temu kembali selektif Model 3 S2 (ambang = persentil 5 kemiripan top-1 val)")
    baris = []
    for s in SUBSET:
        x = dom[s]["temu kembali selektif Model 3 S2"]
        baris.append([SUBSET[s], x["ambang (persentil 5 val)"], x["cakupan val"], x["cakupan test"], x["ACC@1 test diterima"],
                      x["ACC@1 test ditolak"], x["ACC@1 test semua"], x["ACC@1 test pada cakupan 90%"], x["ACC@1 test pada cakupan 80%"]])
    pd_.tabel(["Subset", "Ambang", "Cakupan val (%)", "Cakupan test (%)", "ACC@1 test diterima", "ACC@1 test ditolak",
               "ACC@1 test semua", "ACC@1 pada cakupan 90%", "ACC@1 pada cakupan 80%"], baris,
              {1: "0.0000", **{j: F2 for j in range(2, 9)}})
    warna = baca(T08 / "statistik_warna.json")
    for s in SUBSET:
        pd_.subjudul(f"Rata-rata warna per kelas, {SUBSET[s]} (skala 0-255)")
        baris = []
        awal = pd_.baris + 1
        kelas_json = [k for k in warna[s] if not k.startswith("_")]
        for kl, kk in zip(KELAS[s], kelas_json):
            v = warna[s][kk]
            r = awal + len(baris)
            row = [kl]
            for sp in ("train", "val", "test"):
                row += [v[sp]["R"], v[sp]["G"], v[sp]["B"], v[sp]["saturasi"]]
            row += [f"=SQRT((B{r}-F{r})^2+(C{r}-G{r})^2+(D{r}-H{r})^2)", f"=SQRT((B{r}-J{r})^2+(C{r}-K{r})^2+(D{r}-L{r})^2)"]
            baris.append(row)
        a, b = pd_.tabel(["Kelas", "Train R", "Train G", "Train B", "Train saturasi", "Val R", "Val G", "Val B", "Val saturasi",
                          "Test R", "Test G", "Test B", "Test saturasi", "Jarak RGB train−val", "Jarak RGB train−test"],
                         baris, {j: "0.0" for j in range(1, 15)})
        ws = pd_.ws
        ws.cell(pd_.baris - 1, 1, "Rata-rata atas kelas").font = F_TEBAL
        for col in ("N", "O"):
            c = ws[f"{col}{pd_.baris - 1}"]
            c.value = f"=AVERAGE({col}{a}:{col}{b})"
            c.number_format, c.font = "0.0", F_TEBAL
        pd_.baris += 1
    pd_.lebar([26, 28, 9, 12, 12, 12, 12, 12, 12, 10, 10, 10, 10, 14, 14])

    # ---------- 14. Reproduksi Colab ----------
    rc = Lembar(wb, "Reproduksi Colab", "Reproduksi: run lokal RTX 3050 terhadap run Colab T4 (test, %)", [
        "Colab: eksperimen/hasil/<subset>_<skenario>.json. Lokal: eksperimen/lokal/hasil/. Selisih = lokal − Colab (rumus).",
        "Perbedaan kecil wajar karena fp16 dan GPU berbeda. Klasik hanya ada di Colab untuk BloodMNIST S1 (93,95 di kedua run).",
    ])
    met_r = ["ACC@1", "ACC@5", "mMV@5", "mAP@5", "P@10", "mAP"]
    baris = []
    awal = rc.baris + 1
    for s, k in SEL[:-1]:
        cj = baca(COLAB / f"{s}_{k}.json")
        for m, ck in COLAB_METODE.items():
            d = data[(m, s, k)]
            ct = cj["test"][ck]
            if m == "model3_fusi_rerank":
                pc = cj["parameter terpilih"]["Model 3"]
                par_c = f"k={pc['k']}, α={pc['alpha']}"
                par_l = f"k={d['parameter']['k']}, α={d['parameter']['alpha']}"
            else:
                par_c = par_l = ""
            r = awal + len(baris)
            row = [SUBSET[s], KODE_SK[k], NAMA_METODE[m]]
            for x in met_r:
                row += [d["test"][x], ct[x]]
            row += [f"=D{r}-E{r}", f"=F{r}-G{r}", f"=H{r}-I{r}", f"=J{r}-K{r}", f"=L{r}-M{r}", f"=N{r}-O{r}", par_l, par_c]
            baris.append(row)
    kepala = ["Subset", "Skenario", "Metode"]
    for x in met_r:
        kepala += [f"{JUDUL_METRIK.get(x, x)} lokal", f"{JUDUL_METRIK.get(x, x)} Colab"]
    kepala += [f"Selisih {JUDUL_METRIK.get(x, x)}" for x in met_r] + ["Parameter lokal", "Parameter Colab"]
    a, b = rc.tabel(kepala, baris, {j: F2 for j in range(3, 21)},
                    sorot=lambda i, r: ISI_USULAN if (r[1] == "S2" and r[2].startswith("Model 3")) else None)
    rc.subjudul("Selisih absolut maksimum atas 30 sel neural (rumus)")
    baris = [[f"Selisih {JUDUL_METRIK.get(x, x)}", f"=SUMPRODUCT(MAX(ABS({get_column_letter(16 + i)}{a}:{get_column_letter(16 + i)}{b})))"]
             for i, x in enumerate(met_r)]
    rc.tabel(["Metrik", "Maks |lokal − Colab|"], baris, {1: F2})
    rc.catatan("Selisih mAP penuh -4,62 pada BloodMNIST S1 Model 3 berasal dari k terpilih yang berbeda (val berselisih 4 dari 1.712 kueri). Sel S2 terpilih tidak terpengaruh.")
    rc.subjudul("Verifikasi ulang (notebook 12, 42 sel dari fitur tersimpan)")
    vu = baca(T08 / "verifikasi_ulang.json")["ringkasan"]
    rc.tabel(["Sel", "Metrik dibandingkan", "Sel dengan beda > 1e-6", "Sel dengan pilihan berbeda", "Hitung ulang GPU dipicu", "Menit"],
             [[vu["sel"], vu["metrik dibandingkan"], vu["sel dengan beda > 1e-6"], vu["sel dengan pilihan berbeda"],
               vu["hitung ulang GPU total"], vu["menit"]]], {5: "0.0"})
    rc.lebar([12, 9, 26] + [10] * 18 + [14, 14])

    # ---------- 15. Sensitivitas k ----------
    sk_ = Lembar(wb, "Sensitivitas k", "Sensitivitas k dan α Model 3 S2 (val dan test, %)", [
        "Test dihitung setelah pemilihan untuk melihat kepekaan; tidak dipakai memilih. Sumber: hasil/analisis/sensitivitas_k_<subset>.json (notebook 08).",
    ])
    for s in SUBSET:
        sv = baca(LOKAL / f"analisis/sensitivitas_k_{s}.json")
        sk_.subjudul(f"{SUBSET[s]} (terpilih k={sv['terpilih']['k']}, α={sv['terpilih']['alpha']})")
        baris = []
        for kk in sv["test"]:
            mk = re.match(r"k=(\d+),a=(\d+)", kk)
            kv, av = int(mk.group(1)), int(mk.group(2))
            t = sv["test"][kk]
            baris.append([kv, av, sv["val"][kk]["ACC@1"], sv["val"][kk]["mAP"], t["ACC@1"], t["ACC@5"], t["mAP@5"], t["mAP"],
                          "Ya" if (kv == sv["terpilih"]["k"] and av == sv["terpilih"]["alpha"]) else ""])
        a, b = sk_.tabel(["k", "α", "ACC@1 val", "mAP penuh val", "ACC@1 test", "ACC@5 test", "mAP@5 test", "mAP penuh test", "Terpilih"],
                         baris, {j: F2 for j in range(2, 8)}, sorot=lambda i, r: ISI_USULAN if r[-1] == "Ya" else None)
        ws = sk_.ws
        ws.cell(sk_.baris - 1, 1, "Rentang ACC@1 test (maks − min)").font = F_TEBAL
        c = ws.cell(sk_.baris - 1, 5, f"=MAX(E{a}:E{b})-MIN(E{a}:E{b})")
        c.number_format, c.font = F2, F_TEBAL
        sk_.baris += 1
    sk_.lebar([10, 6, 12, 14, 12, 12, 12, 14, 10])

    # ---------- 16. Efisiensi ----------
    ef = Lembar(wb, "Efisiensi", "Waktu ekstraksi fitur dan waktu kueri (RTX 3050 lokal)", [
        "Waktu ekstraksi dari LAPORAN_HASIL_LOKAL.md (dicatat hanya untuk bagian yang dihitung; bagian yang dilanjutkan setelah terputus dihitung sebagian).",
        "S2 dan S3 memakai 8 pandangan dihedral per citra, sehingga sekitar 8 kali lebih lama daripada S1.",
    ])
    teks = (LOKAL / "LAPORAN_HASIL_LOKAL.md").read_text(encoding="utf-8").split("## Waktu Ekstraksi Fitur")[1]
    baris = []
    awal = ef.baris + 1
    for mm in re.finditer(r"^\| (\w+?)_(s\d)_(\w+) \| (\d+) \| (\d+) \| [\d.]+ \|$", teks, re.M):
        r = awal + len(baris)
        nm = {"biomedclip": "BiomedCLIP", "densenet121": "DenseNet121", "dinov2s": "DINOv2 ViT-S/14", "klasik": "Klasik"}[mm.group(3)]
        baris.append([SUBSET[mm.group(1)], mm.group(2).upper(), nm, int(mm.group(4)), int(mm.group(5)), f"=E{r}/D{r}"])
    a, b = ef.tabel(["Subset", "Skenario", "Ekstraktor", "Detik", "Citra", "Citra per detik"], baris,
                    {3: "#,##0", 4: "#,##0", 5: "0.0"})
    ws = ef.ws
    ws.cell(ef.baris - 1, 1, "Total (jam)").font = F_TEBAL
    c = ws.cell(ef.baris - 1, 4, f"=SUM(D{a}:D{b})/3600")
    c.number_format, c.font = "0.00", F_TEBAL
    ef.baris += 1
    efi = baca(LOKAL / "analisis/efisiensi.json")
    ef.subjudul("Indeks dan waktu kueri Model 3 S2 (αQE + pencarian top-10, 500 kueri satu per satu)")
    baris = []
    for s in SUBSET:
        x = efi[s]
        baris.append([SUBSET[s], x["galeri"], x["dimensi"], x["k"], x["alpha"], x["ukuran indeks MB"], x["waktu bangun DBA detik (GPU)"],
                      x["kueri cuda"]["median ms"], x["kueri cuda"]["p95 ms"], x["kueri cpu"]["median ms"], x["kueri cpu"]["p95 ms"]])
    ef.tabel(["Subset", "Galeri", "Dimensi", "k", "α", "Ukuran indeks (MB)", "Bangun DBA (detik, GPU)", "Kueri GPU median (ms)",
              "Kueri GPU p95 (ms)", "Kueri CPU median (ms)", "Kueri CPU p95 (ms)"], baris,
             {1: "#,##0", 5: "0.0", 6: "0.00", 7: "0.00", 8: "0.00", 9: "0.00", 10: "0.00"})
    ef.lebar([12, 10, 18, 10, 10, 14, 14, 14, 14, 14, 14])

    # ---------- isi Ringkasan ----------
    lg = data[("model3_fusi_rerank", "bloodmnist", "s2")]["lingkungan"]
    r = rg.baris
    ws0.cell(r, 1, "Judul: Temu Kembali Citra Medis Zero-Shot Menggunakan Fitur Pre-trained DINOv2 dan Re-ranking Query Expansion pada Dataset MedMNIST+").font = F_BIASA
    rg.baris += 1
    ws0.cell(rg.baris, 1, "Semua angka dalam persen kecuali disebut lain. Angka utama berasal dari run lokal.").font = F_CATATAN
    rg.baris += 2
    rg.subjudul("Hasil utama (rumus ke lembar Hasil Test, Hasil Validasi, Pembanding Mahbod)")
    baris = []
    for s_i, s in enumerate(SUBSET):
        kk = kunci(s, "s2", "Model 3 (fusi + DBA, αQE)")
        rt, rv = BARIS_TEST[kk], BARIS_VAL[kk]
        c_acc = get_column_letter(5 + 3 * s_i)
        baris.append([SUBSET[s], "Model 3 S2", f"='Hasil Validasi'!F{rv}", f"='Hasil Test'!F{rt}",
                      f"='Hasil Test'!P{rt}", f"='Hasil Test'!Q{rt}", f"='Hasil Test'!I{rt}", f"='Hasil Test'!J{rt}",
                      f"='Hasil Test'!N{rt}", f"='Pembanding Mahbod'!{c_acc}{r_conch}", f"='Pembanding Mahbod'!{c_acc}{r_uni}"])
    rg.tabel(["Subset", "Model usulan", "ACC@1 val", "ACC@1 test", "IK 95% bawah", "IK 95% atas", "mMV@5", "mAP@5",
              "mAP penuh", "CONCH (Mahbod) ACC@1", "UNI (Mahbod) ACC@1"], baris, {j: F2 for j in range(2, 11)},
             sorot=lambda i, r: ISI_USULAN)
    rg.subjudul("Protokol")
    for t in [
        "Galeri = data train, data validasi dipakai memilih parameter (deskriptor klasik, token DINOv2, k, α, w), data test menjadi kueri akhir dan dipakai sekali.",
        "Hasil relevan bila kelasnya sama dengan kelas kueri. Similaritas kosinus setelah normalisasi L2. Semua ekstraktor dibekukan, tanpa pelatihan.",
        "Aturan pilih: ACC@1 validasi tertinggi, seri dipecah mAP penuh validasi. Model usulan = konfigurasi Model 1 sampai 3 terbaik di S1 sampai S3.",
        "Uji statistik: IK 95% dari 1.000 resampel bootstrap atas kueri; McNemar eksak untuk ACC@1 dua metode pada kueri yang sama.",
        f"Perangkat run lokal: {lg['perangkat']} {lg['vram_gb']:.0f} GB, Python {lg['python']}, PyTorch {lg['torch']}, CUDA {lg['cuda']}. Run awal: GPU T4 Google Colab.",
    ]:
        ws0.cell(rg.baris, 1, "• " + t).font = F_BIASA
        rg.baris += 1
    rg.baris += 1
    rg.subjudul("Dataset")
    rg.tabel(["Subset", "Ukuran", "Galeri (train)", "Validasi", "Test", "Kelas", "Catatan"], [
        ["BloodMNIST", "224 px", 11959, 1712, 3421, 8, "Satu laboratorium, CellaVision DM96; pembagian 7:1:2"],
        ["PathMNIST", "128 px (bikubik ke 224)", 89996, 10004, 7180, 9, "Train/val dari NCT-CRC-HE-100K, test dari CRC-VAL-HE-7K (kohort lain)"],
    ], {2: "#,##0", 3: "#,##0", 4: "#,##0"})
    rg.subjudul("Metode")
    rg.tabel(["Metode", "Deskripsi"], [
        ["Klasik", "Histogram warna HSV, LBP, GLCM, atau gabungannya; deskriptor dipilih dengan val"],
        ["DenseNet121", "CNN ImageNet beku, global average pooling 1.024 dimensi (pembanding Mahbod dkk. (2025))"],
        ["BiomedCLIP", "ViT-B/16 beku, embedding citra (pembanding Mahbod dkk. (2025))"],
        ["Model 1 (DINOv2)", "DINOv2 ViT-S/14 beku, token CLS 384 dimensi (rata-rata patch diuji di val)"],
        ["Model 2 (fusi)", "Konkatenasi embedding DINOv2 dan BiomedCLIP yang dinormalisasi L2 (896 dimensi), bobot setara"],
        ["Model 3 (fusi + DBA, αQE)", "Model 2 + database-side augmentation pada galeri dan α-query expansion pada kueri; k, α dipilih di val"],
        ["Model 4 (analisis lanjutan)", "Model 3 S2 + histogram HSV (fusi awal atau akhir), dipilih murni dengan val; tidak dipakai memilih model usulan"],
    ])
    rg.subjudul("Skenario")
    rg.tabel(["Kode", "Skenario", "Isi"], [
        ["S1", "Asli", "Citra asli, hanya pengubahan ukuran dan normalisasi bawaan model (setara protokol Mahbod dkk. (2025))"],
        ["S2", "TTA", "Rata-rata 8 embedding dihedral (rotasi 0/90/180/270 dan cerminnya), lalu normalisasi L2"],
        ["S3", "Praproses + TTA", "BloodMNIST: CLAHE kanal L (CIELAB); PathMNIST: normalisasi stain Macenko, lalu TTA"],
        ["S3m", "Macenko berpengaman + TTA", "Hanya PathMNIST, analisis lanjutan: S3 dengan pengaman untuk 251 citra yang rusak oleh Macenko"],
    ])
    rg.subjudul("Metrik")
    rg.tabel(["Metrik", "Definisi"], [
        ["ACC@k", "Proporsi kueri dengan minimal satu hasil sekelas di k teratas (ACC@1 = metrik utama)"],
        ["mMV@5", "Proporsi kueri yang label mayoritas 5 teratasnya sama dengan label kueri; seri dihitung benar (kode Mahbod dkk. (2025))"],
        ["mAP@5", "Rata-rata AP@5 atas kueri (kode Mahbod dkk. (2025))"],
        ["P@k", "Rata-rata proporsi hasil relevan di k teratas (Denner dkk.)"],
        ["mAP penuh", "Rata-rata AP atas seluruh galeri; menilai urutan seluruh peringkat"],
        ["ACC@1 makro", "Rata-rata ACC@1 per kelas"],
    ])
    rg.subjudul("Isi lembar")
    rg.tabel(["Lembar", "Isi"], [
        ["Hasil Test", "42 sel (6 metode × S1-S3 × 2 subset, ditambah S3m PathMNIST): semua metrik test dan IK 95%"],
        ["Hasil Validasi", "Metrik validasi untuk sel yang sama, dengan selisih val − test"],
        ["Pemilihan Model", "Tabel pivot ACC@1 val dan test dan alasan pilihan"],
        ["Grid k-α Validasi", "Grid DBA + αQE pada val untuk Model 3 dan ablasi DINOv2 + re-ranking"],
        ["Ablasi", "Komponen Model 3, token DINOv2, deskriptor klasik"],
        ["ACC@1 per Kelas", "ACC@1 test per kelas untuk setiap sel"],
        ["Uji Statistik", "McNemar Model 3 terhadap pembanding, Model 4, dan S3m"],
        ["Pembanding Mahbod", "Angka Mahbod dkk. (2025), selisih terhadap BiomedCLIP/CONCH/UNI, posisi terhadap IK 95%"],
        ["Model 4", "Konfigurasi terpilih, selisih berpasangan, stabilitas bootstrap, per kelas, kurva w"],
        ["Model 4 Grid Val", "143 kandidat Model 4 per subset pada val"],
        ["S3m Macenko", "Status pengaman per split dan kelas, ACC@1 S2/S3/S3m"],
        ["Pergeseran Domain", "Kemiripan top-1, AUROC, temu kembali selektif, statistik warna per kelas"],
        ["Reproduksi Colab", "Lokal terhadap Colab untuk 30 sel neural dan verifikasi ulang 42 sel"],
        ["Sensitivitas k", "Val dan test untuk semua k, α pada Model 3 S2"],
        ["Efisiensi", "Waktu ekstraksi per sel dan waktu kueri"],
    ])
    rg.catatan("Warna baris: hijau tebal = model usulan (Model 3 S2); kuning = analisis lanjutan (Model 4, S3m). Kolom selisih, posisi IK, signifikansi, dan jarak warna berupa rumus.")
    rg.catatan("Dibangun oleh rekap/buat_rekap.py dari JSON di eksperimen/lokal/hasil/ dan eksperimen/hasil/.")
    rg.lebar([26, 26, 14, 12, 12, 12, 12, 12, 12, 14, 14])

    KELUARAN.parent.mkdir(parents=True, exist_ok=True)
    wb.save(KELUARAN)
    print("tersimpan:", KELUARAN)


if __name__ == "__main__":
    main()

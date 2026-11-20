# Builds hasil/LAPORAN_HASIL_LOKAL.md from the per-method JSON files written by notebooks 01-06.
import os, json, glob
import medret as mr

METODE = [('klasik', 'Klasik (HSV/LBP/GLCM)'), ('densenet121', 'DenseNet121'), ('biomedclip', 'BiomedCLIP'),
          ('model1_dinov2', 'Model 1 (DINOv2)'), ('model2_fusi', 'Model 2 (fusi)'),
          ('model3_fusi_rerank', 'Model 3 (fusi + DBA, αQE)')]
USULAN = ('model1_dinov2', 'model2_fusi', 'model3_fusi_rerank')
NAMA_SUBSET = {'bloodmnist': 'BloodMNIST 224 px', 'pathmnist': 'PathMNIST 128 px'}
NAMA_SKEN = {'s1': 'S1 asli', 's2': 'S2 TTA', 's3': 'S3 praproses + TTA'}
# names used in the earlier Colab result files (eksperimen/hasil/<subset>_<scen>.json, key "test")
NAMA_REF = {'densenet121': 'DenseNet121', 'biomedclip': 'BiomedCLIP', 'model1_dinov2': 'Model 1 (DINOv2)',
            'model2_fusi': 'Model 2 (fusi)', 'model3_fusi_rerank': 'Model 3 (fusi + DBA, aQE)'}
# classical reference from an earlier run of the same descriptors (only BloodMNIST S1 was run there)
REF_KLASIK = {('bloodmnist', 's1'): ('Warna HSV', 93.95)}
# Mahbod dkk. [4], values reported in the paper: mAP@5, mMV@5, ACC@1
MAHBOD = {'DenseNet121': {'bloodmnist': (87.43, 89.82, 84.41), 'pathmnist': (87.23, 87.52, 84.19)},
          'BiomedCLIP': {'bloodmnist': (93.15, 93.89, 91.49), 'pathmnist': (93.92, 94.21, 92.34)},
          'CONCH': {'bloodmnist': (95.16, 95.64, 93.92), 'pathmnist': (95.73, 95.43, 94.96)},
          'UNI': {'bloodmnist': (97.05, 96.90, 96.78), 'pathmnist': (96.61, 96.71, 96.36)}}
REF_DIR = os.path.join(mr.LOKAL, '..', 'hasil')


def f(x, d=2):
    return '' if x is None else f'{round(x, d) + 0.0:.{d}f}'.replace('.', ',')


def fp(p):
    return f'{p:.2g}'.replace('.', ',') if p >= 1e-3 else f'{p:.1e}'.replace('.', ',')


def _ref(sub, scen):
    p = os.path.join(REF_DIR, f'{sub}_{scen}.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def _param(r):
    p = r.get('parameter', {})
    if 'k' in p:
        return f"k={p['k']}, α={p['alpha']}"
    return ', '.join(f'{v}' for v in p.values())


def buat_laporan():
    R = {(m, s, c): mr.baca(m, s, c) for m, _ in METODE for s in mr.UKURAN for c in ('s1', 's2', 's3')}
    ada = {k: v for k, v in R.items() if v}
    if not ada:
        raise RuntimeError('belum ada hasil di ' + mr.HASIL)
    env = next(iter(ada.values()))['lingkungan']
    L = ['# Laporan Hasil Eksperimen Lokal MedMNIST+', '',
         f"Dibuat otomatis oleh notebook 07. Perangkat: {env['perangkat']}"
         + (f" ({env.get('vram_gb')} GB)" if env.get('vram_gb') else '')
         + f", PyTorch {env['torch']}, CUDA {env['cuda']}, Python {env['python']}, {env['os']}."
         + (f" **Uji kecil: hanya {env['batas_citra']} citra pertama per split, angka tidak bermakna.**" if env['batas_citra'] else ''),
         '', 'Galeri = train, parameter (deskriptor klasik, token DINOv2, k, α) dipilih dengan kueri validasi, '
         'kueri akhir = test. Semua angka dalam persen.', '',
         f'Sel selesai: {len(ada)} dari 36.', '']

    L += ['## Tabel 3. Hasil pengujian per skenario (test)', '']
    for sub in mr.UKURAN:
        L += [f'### {NAMA_SUBSET[sub]}', '', '| Skenario | Model | ' + ' | '.join(mr.METRIK[:-1]) + ' | mAP penuh | Parameter |',
              '|---|---|' + '---|' * (len(mr.METRIK) + 1)]
        for scen in ('s1', 's2', 's3'):
            first = True
            for m, nama in METODE:
                r = R[(m, sub, scen)]
                cells = [f(r['test'][k]) for k in mr.METRIK] + [_param(r)] if r else ['belum'] + [''] * len(mr.METRIK)
                L.append(f"| {NAMA_SKEN[scen] if first else ''} | {nama} | " + ' | '.join(cells) + ' |')
                first = False
        L.append('')

    L += ['## Validasi dan Pemilihan Model Usulan', '',
          'ACC@1 validasi. Model usulan = konfigurasi Model 1 sampai 3 dengan ACC@1 validasi tertinggi (seri: mAP penuh).', '']
    pilih = {}
    for sub in mr.UKURAN:
        L += [f'### {NAMA_SUBSET[sub]}', '', '| Model | S1 | S2 | S3 |', '|---|---|---|---|']
        for m, nama in METODE:
            L.append(f'| {nama} | ' + ' | '.join(f(R[(m, sub, c)]['val']['ACC@1']) if R[(m, sub, c)] else 'belum'
                                                 for c in ('s1', 's2', 's3')) + ' |')
        kand = [(m, c) for m in USULAN for c in ('s1', 's2', 's3') if R[(m, sub, c)]]
        if kand:
            m, c = max(kand, key=lambda mc: (R[(mc[0], sub, mc[1])]['val']['ACC@1'], R[(mc[0], sub, mc[1])]['val']['mAP']))
            pilih[sub] = (m, c)
            nama = dict(METODE)[m]
            L += ['', f"Terpilih: **{nama}, {c.upper()}** (validasi ACC@1 {f(R[(m, sub, c)]['val']['ACC@1'])})."]
            semua = [(mm, cc) for mm, _ in METODE for cc in ('s1', 's2', 's3') if R[(mm, sub, cc)]]
            mb, cb = max(semua, key=lambda mc: R[(mc[0], sub, mc[1])]['val']['ACC@1'])
            if mb not in USULAN:
                L.append(f"Catatan: ACC@1 validasi tertinggi secara keseluruhan dimiliki pembanding {dict(METODE)[mb]} {cb.upper()}.")
        L.append('')

    L += ['## Tabel 4. Perbandingan dengan Mahbod dkk. [4] (test)', '',
          '| Model | Sumber | Blood mAP@5 | Blood mMV@5 | Blood ACC@1 | Path mAP@5 | Path mMV@5 | Path ACC@1 |', '|---|---|---|---|---|---|---|---|']
    for nama, v in MAHBOD.items():
        L.append(f'| {nama} | Mahbod dkk. [4] | ' + ' | '.join(f(x) for sub in mr.UKURAN for x in v[sub]) + ' |')
    row = []
    for sub in mr.UKURAN:
        if sub in pilih:
            t = R[(pilih[sub][0], sub, pilih[sub][1])]['test']
            row += [f(t['mAP@5']), f(t['mMV@5']), f(t['ACC@1'])]
        else:
            row += ['belum'] * 3
    lab = '; '.join(f'{sub[:5].capitalize()}: {dict(METODE)[m]} {c.upper()}' for sub, (m, c) in pilih.items())
    L += [f'| Model usulan ({lab}) | Penelitian ini | ' + ' | '.join(row) + ' |', '']

    L += ['## Selisih terhadap Hasil Sebelumnya (Colab T4)', '',
          'Selisih = lokal dikurangi hasil sebelumnya di eksperimen/hasil/. Perbedaan kecil wajar karena fp16 dan GPU berbeda. '
          'Selisih ACC@1 lebih dari 0,5 poin perlu diperiksa.', '',
          '| Subset | Skenario | Model | ACC@1 lokal | ACC@1 sebelumnya | Selisih ACC@1 | Selisih mAP penuh | Parameter lokal / sebelumnya |',
          '|---|---|---|---|---|---|---|---|']
    for sub in mr.UKURAN:
        for scen in ('s1', 's2', 's3'):
            ref = _ref(sub, scen)
            for m, nama in METODE:
                r = R[(m, sub, scen)]
                if not r:
                    continue
                if m == 'klasik':
                    if (sub, scen) in REF_KLASIK:
                        dn, v = REF_KLASIK[(sub, scen)]
                        t = r['varian'][dn]['test']['ACC@1']
                        L.append(f'| {sub} | {scen} | Klasik {dn} | {f(t)} | {f(v)} | {f(t - v)} |  |  |')
                    continue
                if not ref or NAMA_REF[m] not in ref['test']:
                    continue
                t, rt = r['test'], ref['test'][NAMA_REF[m]]
                par = ''
                if m == 'model1_dinov2':
                    par = f"{r['parameter']['token']} / {ref.get('dinov2 token terpilih')}"
                elif m == 'model3_fusi_rerank':
                    pr = ref['parameter terpilih']['Model 3']
                    par = f"{_param(r)} / k={pr['k']}, α={pr['alpha']}"
                L.append(f"| {sub} | {scen} | {nama} | {f(t['ACC@1'])} | {f(rt['ACC@1'])} | {f(t['ACC@1'] - rt['ACC@1'])} | "
                         f"{f(t['mAP'] - rt['mAP'])} | {par} |")
    L.append('')

    L += ['## Uji McNemar ACC@1 (Model 3 terhadap pembanding, skenario sama)', '',
          '| Subset, skenario | Klasik | DenseNet121 | BiomedCLIP | Model 1 | Model 2 |', '|---|---|---|---|---|---|']
    for sub in mr.UKURAN:
        for scen in ('s1', 's2', 's3'):
            r = R[('model3_fusi_rerank', sub, scen)]
            if not r:
                continue
            cells = []
            for m in ('klasik', 'densenet121', 'biomedclip', 'model1_dinov2', 'model2_fusi'):
                t = r.get('mcnemar ACC@1', {}).get(m)
                if not t:
                    cells.append(''); continue
                arah = ' (pembanding lebih tinggi)' if t['usulan salah, pembanding benar'] > t['usulan benar, pembanding salah'] else ''
                cells.append(f"p = {fp(t['p'])}{arah}")
            L.append(f'| {sub} {scen} | ' + ' | '.join(cells) + ' |')
    L.append('')

    wp = os.path.join(mr.HASIL, 'waktu_ekstraksi.json')
    if os.path.exists(wp):
        w = json.load(open(wp, encoding='utf-8'))
        L += ['## Waktu Ekstraksi Fitur', '', 'Dicatat hanya untuk bagian yang dihitung (bagian yang dilanjutkan setelah terputus dihitung sebagian).', '',
              '| Subset, skenario, model | Detik | Citra | Citra per detik |', '|---|---|---|---|']
        tot = 0
        for tag, v in sorted(w.items()):
            d, n = sum(x['detik'] for x in v.values()), sum(x['citra'] for x in v.values())
            tot += d
            L.append(f'| {tag} | {d:.0f} | {n} | {n / max(d, 1e-9):.1f} |')
        L += ['', f'Total waktu ekstraksi tercatat: {tot / 3600:.2f} jam.', '']

    out = os.path.join(mr.HASIL, 'LAPORAN_HASIL_LOKAL.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    return out

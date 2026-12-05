# Pipelines

The same protocol runs in three places: gallery = train, every choice made on val, test used once. The pipelines differ only in where they run and how much they cover.

| Pipeline | Where | Covers | Results |
|---|---|---|---|
| `kode/` + `Eksperimen_MedMNIST_Colab.ipynb` | Google Colab GPU | Models 1-3 and the DenseNet121 and BiomedCLIP baselines, S1-S3, both subsets | `hasil/<subset>_<scenario>.json` |
| `lokal/` notebooks 00-12 | local GPU | the full 36-cell grid including classical descriptors, plus the follow-up analyses | `lokal/hasil/` |
| `lengkap/MedMNIST_Temu_Kembali_Lengkap.ipynb` | Colab or local | everything above in one notebook | `lengkap/hasil/` |

The replication notebook `demo/Fase1_Dataset_Praproses_Reproduksi_Mahbod.ipynb` stands on its own and runs from download to metrics. See [../../docs/replication.md](../../docs/replication.md).

The local run is the reference. `lokal/hasil/LAPORAN_HASIL_LOKAL.md` (written by `lokal/laporan.py`) lists every cell next to its Colab counterpart and the difference between them.

## Not Stored in the Repo

- MedMNIST+ images and extracted features (`.npy`). Each pipeline downloads the data and recreates the features: `lokal/` and `lengkap/` write to their own `kerja/` folder, which git ignores.
- Model weights. They are downloaded by `torchvision`, `open_clip` and `timm` on first use.

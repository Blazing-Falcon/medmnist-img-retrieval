# Local Run and Follow-up Analyses

Notebooks that run the full grid (6 methods × 3 scenarios × 2 subsets = 36 cells) on a local GPU, followed by the follow-up analyses. This run is the source of the final numbers. The protocol matches the Colab pipeline in `../kode/`: the gallery is train, every choice is made on val, and test is used once.

```
lokal/
  medret.py                     shared module: data, extraction, retrieval, metrics, bootstrap CI, McNemar
  praproses.py, klasik.py       S3 colour preprocessing and classical descriptors
  lanjut.py, analisis.py        helpers for the follow-up analyses
  laporan.py                    builds hasil/LAPORAN_HASIL_LOKAL.md
  jalankan.py                   runs the notebooks in order and saves their outputs
  00_siapkan_data.ipynb         download data, build S3 images
  01-06                         classical, DenseNet121, BiomedCLIP, Model 1, Model 2, Model 3
  07_laporan.ipynb              summary of the 36 cells and comparison with the Colab run
  08_analisis.ipynb             confusion matrices, k and α sensitivity, examples, t-SNE, timing
  09-12                         S3m, Model 4, domain shift, recheck of all saved cells
  hasil/                        result JSON per method, subset and scenario
    perquery/                     per-query ACC@1 for McNemar
    analisis/                     outputs of notebook 08
    tahap08/                      outputs of notebooks 09-12
  docs/                         setup, running, run notes
```

- [docs/setup.md](docs/setup.md): environment on Windows with CUDA.
- [docs/running.md](docs/running.md): `jalankan.py` options and the working folder.
- [docs/run-notes.md](docs/run-notes.md): hardware, how this run compares with Colab, and the GPU recheck.

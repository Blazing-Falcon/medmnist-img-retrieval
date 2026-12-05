# Experiments

Everything that produces the numbers: feature extraction with frozen backbones, retrieval, re-ranking and evaluation on BloodMNIST and PathMNIST. The same protocol is implemented three ways (a Colab script pipeline, local notebooks and one end-to-end notebook) so each run can be checked against the others. The final numbers come from `lokal/hasil/`.

```
eksperimen/
  kode/                                    Colab script pipeline
    preprocess.py                            S3 colour preprocessing (CLAHE, Macenko)
    extract.py                               frozen feature extraction (DenseNet121, BiomedCLIP, DINOv2-S)
    evaluate.py                              retrieval, re-ranking, metrics, McNemar
  Eksperimen_MedMNIST_Colab.ipynb          drives kode/ on a Colab GPU for S1-S3
  hasil/                                   Colab results per subset and scenario
  demo/
    Fase1_Dataset_Praproses_Reproduksi_Mahbod.ipynb   replication of Mahbod et al. (2025)
  lokal/                                   local run of the full grid and follow-up analyses
  lengkap/                                 one notebook that runs the whole study end to end
  docs/                                    how the three pipelines relate
```

- [docs/pipelines.md](docs/pipelines.md): what each pipeline covers and what isn't stored in the repo.
- [lokal/README.md](lokal/README.md): the local notebooks, which produce the final numbers.
- [../docs/methodology.md](../docs/methodology.md): the method itself.

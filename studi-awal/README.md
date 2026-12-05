# Pilot Experiments

A quick check, run before the main grid, of whether frozen pre-trained features are strong enough for retrieval on MedMNIST+ and whether re-ranking helps. It runs on CPU with gallery = train and queries = test, and covers BloodMNIST, BreastMNIST and RetinaMNIST. Unlike the main study, k was not chosen on val here, so these numbers are only indicative.

```
studi-awal/
  extract.py        feature extraction: DenseNet121, BiomedCLIP, DINOv2-S/B (CLS token and mean of patch tokens)
  evaluate.py       ACC@1, mMV@5, mAP@5, full mAP, with and without αQE and DBA
  audit_dups.py     exact and near-duplicate audit between gallery and queries
  audit_pix.py      pixel-level nearest neighbours and label agreement of duplicates
  hasil-pilot.txt   results for the three subsets
  docs/             usage and findings
```

See [docs/pilot.md](docs/pilot.md).

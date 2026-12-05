# Results Workbook

`Rekap_Eksperimen_MedMNIST.xlsx` gathers every result in one place: test and val results for all cells, model selection, the k and α grid, ablations, per-class ACC@1, McNemar tests, the comparison with Mahbod et al. (2025), Model 4, S3m, domain shift, the Colab reproduction, k sensitivity and timing. Derived columns are Excel formulas, so the workbook stays traceable to the JSON it was built from.

```
rekap/
  buat_rekap.py                     builds the workbook from the result JSON
  Rekap_Eksperimen_MedMNIST.xlsx    the workbook
  docs/                             how to rebuild it
```

See [docs/rebuild.md](docs/rebuild.md).

# Rebuilding the Workbook

From the repo root, with `openpyxl` installed:

```
python rekap/buat_rekap.py
```

The script reads `eksperimen/lokal/hasil/` (local run, including `tahap08/`) and `eksperimen/hasil/` (Colab run), then overwrites `rekap/Rekap_Eksperimen_MedMNIST.xlsx`.

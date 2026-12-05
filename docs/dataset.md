# Dataset

Two 2D subsets of MedMNIST+ (J. Yang et al., "MedMNIST+: 18x Standardized Datasets for 2D and 3D Biomedical Image Classification with Multiple Size Options," Zenodo, 2024), released under CC BY 4.0. Neither the images nor the extracted features are stored in this repo. `eksperimen/lokal/00_siapkan_data.ipynb` downloads the data with the `medmnist` package (`medret.siapkan_data`) into `eksperimen/lokal/kerja/`, which git ignores.

| Subset | Content | Classes | Size used | train (gallery) | val | test |
|---|---|---|---|---|---|---|
| BloodMNIST | peripheral blood cell microscopy | 8 | 224 px | 11,959 | 1,712 | 3,421 |
| PathMNIST | colorectal histopathology patches | 9 | 128 px | 89,996 | 10,004 | 7,180 |

Split counts: `n` field of `eksperimen/hasil/bloodmnist_s1.json` and `eksperimen/hasil/pathmnist_s1.json`. Class counts: `NCLS` in `eksperimen/lokal/medret.py`.

The official splits are used unchanged. In PathMNIST, train and val are drawn from NCT-CRC-HE-100K and test comes from the separate CRC-VAL-HE-7K set. That gap shows up in the results: val ACC@1 is much higher than test ACC@1 on PathMNIST (see the val columns of `eksperimen/lokal/hasil/*_pathmnist_*.json`), and notebook 11 looks into the shift.

PathMNIST is used at 128 px rather than 224 px, as in Mahbod et al. (2025). All extractors resize it to 224 px with bicubic interpolation.

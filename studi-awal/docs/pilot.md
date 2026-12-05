# Pilot

## Usage

```
python extract.py <npz folder> <feature folder> bloodmnist dinov2s
python evaluate.py <feature folder>
```

## Findings

Numbers are test ACC@1 in percent, from `../hasil-pilot.txt`.

- **BloodMNIST:** BiomedCLIP reaches 91.5 and DINOv2-S (CLS) 89.5. Fusing DINOv2-S with BiomedCLIP gives 94.4 to 95.0, and 95.3 to 95.7 after DBA + αQE.
- **RetinaMNIST:** too hard for every feature, with ACC@1 between 47.0 and 54.0.
- **BreastMNIST:** 156 test queries, with ACC@1 between 75.6 and 88.5.

These results led the main study to focus on BloodMNIST and add PathMNIST, which is also used in Mahbod et al. (2025).

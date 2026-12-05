# Running

`jalankan.py` executes the notebooks in order and saves them with their outputs.

```powershell
python jalankan.py --batas 64                               # smoke test: 64 images per split
python jalankan.py                                          # full run, notebooks 00-07
python jalankan.py --subsets bloodmnist --skenario s1       # part of the grid
python jalankan.py --mulai 08 --sampai 12                   # follow-up analyses
```

| Option | Default | Meaning |
|---|---|---|
| `--subsets` | `bloodmnist,pathmnist` | subsets to run |
| `--skenario` | `s1,s2,s3` | scenarios to run |
| `--batas` | `0` | if > 0, only the first N images per split; results go to `hasil_uji<N>/` |
| `--bs` | `64` | GPU batch size |
| `--mulai`, `--sampai` | `00`, `07` | first and last notebook number |
| `--keluaran` | this folder | where executed notebooks are saved (smoke tests go to `kerja/`) |

## Working Folder

Data, S3 images and features are written to `kerja/` (override with `MEDRET_KERJA`), which git ignores. Extraction saves in shards of 2,048 images, so an interrupted run resumes from the last finished shard. If the GPU runs out of memory, the batch size is halved and the batch retried (`medret._jalankan`).

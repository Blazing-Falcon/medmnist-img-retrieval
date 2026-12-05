# Configuration

Copy `config.example.toml` to `config.local.toml` (git ignores it) to set the write-up and code links shown on the home page. A filled `tautan_laporan` also adds a QR code.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DASH_DB` | `db` | db folder |
| `DASH_BOBOT` | `db/bobot` | model weights folder |
| `DASH_THREADS` | `2` | torch CPU threads for upload inference |
| `DASH_PRELOAD` | empty | `1` loads the models at start instead of on the first upload |
| `DASH_UNGGAH_PER_MENIT` | `10` | uploads allowed per client address per minute |
| `DASH_PROXY` | empty | `1` trusts the rightmost `X-Forwarded-For` entry as the client address |
| `RISET_DIR` | empty | research repo root; only for building db/ and for tests marked `riset` |

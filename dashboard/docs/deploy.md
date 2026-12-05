# Deploy

- Python 3.12, CPU torch (install line in [setup.md](setup.md)), `pip install -r requirements.txt`.
- Copy `db/` whole (1.9 GB, including model weights in `db/bobot`). `db/manifest.json` holds the sha256 of every file. To check a copy:

  ```bash
  python -c "import json,hashlib,pathlib as p; m=json.load(open('db/manifest.json')); print([f for f,v in m['berkas'].items() if hashlib.sha256(p.Path('db',f).read_bytes()).hexdigest()!=v['sha256']] or 'cocok')"
  ```

- Run a single process: `python -m uvicorn main:app --host 127.0.0.1 --port 8000`. One process already limits inference to one request at a time with a queue of three. More workers multiply RAM.
- Health check: `GET /sehat` (200, JSON).
- Plan for at least 2.5 GB of RAM. Measured peak memory and upload times are in [verification.md](verification.md#v5-memory-and-speed).
- Uploads are capped at 5 MB per file and 6 MiB per request. Set the same limit on the reverse proxy (for example `client_max_body_size 6m`), and set `DASH_PROXY=1` behind a proxy.
- TLS and the domain are handled by the reverse proxy.

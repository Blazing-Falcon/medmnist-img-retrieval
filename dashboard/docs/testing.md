# Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                    # fast: numbers, routes, uploads
python -m pytest tests -q -m riset           # top-10 against the research analysis files (needs RISET_DIR)
python -m pytest tests -q -m lambat          # Playwright: layout, console, keyboard flow
```

The `lambat` tests use Playwright's Chromium, or a system browser through `PW_CHANNEL=msedge`. Set `DASH_BUKTI=<folder>` to keep screenshots. Results of the last full verification are in [verification.md](verification.md).

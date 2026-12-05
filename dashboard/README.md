# Retrieval Dashboard

A small FastAPI site for exploring the retrieval results and trying queries: pick a test image or upload one, compare the top hits of every method, and see what re-ranking changes. Every number comes from `db/`, which is rebuilt from the research features, so the templates hold no hard-coded metrics.

```
dashboard/
  main.py               FastAPI app: routes, upload limits, inference queue
  data.py               reader for db/ (metrics, top-k, memory-mapped gallery, image tiles)
  app/
    cari.py             query vector to gallery search, including αQE for Models 3 and 4
    inferensi.py        CPU feature extraction for uploads
    templat/, static/   Jinja2 templates, CSS, htmx and Alpine (licences in static/vendor/LISENSI.md)
  bangun_db/            builds db/ from the research repo; angka_rujukan*.json hold reference numbers for tests
  skrip/                weight download, CPU parity check, load test
  tests/                pytest suite
  config.example.toml   template for local settings
  docs/                 setup, configuration, testing, deploy, verification
```

| Route | Content |
| --- | --- |
| `/` | headline numbers, per-class ACC@1, most-confused class pairs |
| `/coba` | query from the test set, from the gallery, or an upload; top-5 or top-10 |
| `/bandingkan` | one query, top-5 from all seven methods |
| `/rerank` | Model 2 against Model 3 rankings for the same query |
| `/hasil` | metrics per scenario with the Mahbod et al. (2025) reference values |
| `/sehat` | health check JSON |

Docs: [setup](docs/setup.md) · [configuration](docs/configuration.md) · [testing](docs/testing.md) · [deploy](docs/deploy.md) · [verification](docs/verification.md)

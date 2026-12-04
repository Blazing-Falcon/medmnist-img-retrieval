"""Konfigurasi pytest: aplikasi dibaca dari satu tempat, db/ harus sudah dibangun."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Uji unggahan mengirim puluhan berkas dari satu alamat; batas per alamat diuji tersendiri.
os.environ.setdefault("DASH_UNGGAH_PER_MENIT", "1000")
sys.path.insert(0, HERE)

import data as D  # noqa: E402


@pytest.fixture(scope="session")
def db_siap():
    assert os.path.exists(os.path.join(D.DB, "metrik.json")), \
        "db/ belum dibangun: jalankan python -m bangun_db.bangun"
    return D


@pytest.fixture(scope="session")
def klien(db_siap):
    from starlette.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c

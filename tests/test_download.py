import zipfile

import pytest
import requests

from turbofan import download
from turbofan.download import FD001_FILES, extract_fd001


def test_extract_fd001_pulls_only_the_fd001_files(tmp_path):
    archive_path = tmp_path / "CMAPSSData.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train_FD001.txt", "1 1\n")
        archive.writestr("test_FD001.txt", "1 1\n")
        archive.writestr("RUL_FD001.txt", "112\n")
        archive.writestr("train_FD002.txt", "should stay in the zip\n")
        archive.writestr("readme.txt", "notes\n")

    destination = tmp_path / "data"
    written = extract_fd001(archive_path, destination)

    assert written == [destination / name for name in FD001_FILES]
    assert (destination / "train_FD001.txt").read_text() == "1 1\n"
    assert (destination / "RUL_FD001.txt").read_text() == "112\n"
    assert not (destination / "train_FD002.txt").exists()


def _write_fd001_zip(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CMAPSSData/train_FD001.txt", "1 1\n")
        archive.writestr("CMAPSSData/test_FD001.txt", "1 1\n")
        archive.writestr("CMAPSSData/RUL_FD001.txt", "112\n")
        archive.writestr("CMAPSSData/train_FD002.txt", "should stay in the zip\n")


def _write_nasa_style_zip(path, tmp_path):
    # NASA's download is an outer zip that holds CMAPSSData.zip.
    inner = tmp_path / "inner" / "CMAPSSData.zip"
    inner.parent.mkdir()
    _write_fd001_zip(inner)
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr("6. Turbofan Engine Degradation Simulation Data Set/readme.txt", "notes\n")
        outer.writestr("__MACOSX/._CMAPSSData.zip", "not a real zip")
        outer.write(inner, "6. Turbofan Engine Degradation Simulation Data Set/CMAPSSData.zip")


def test_extract_fd001_opens_a_nested_zip(tmp_path):
    archive_path = tmp_path / "nasa.zip"
    _write_nasa_style_zip(archive_path, tmp_path)

    destination = tmp_path / "data"
    written = extract_fd001(archive_path, destination)

    assert written == [destination / name for name in FD001_FILES]
    assert (destination / "train_FD001.txt").read_text() == "1 1\n"
    assert (destination / "RUL_FD001.txt").read_text() == "112\n"
    assert not (destination / "train_FD002.txt").exists()


def test_extract_fd001_raises_a_clear_error_when_files_are_missing(tmp_path):
    archive_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("readme.txt", "no data here\n")

    with pytest.raises(FileNotFoundError, match="train_FD001.txt"):
        extract_fd001(archive_path, tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_ensure_fd001_handles_a_fresh_nested_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fake_download(destination, url=None):
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_nasa_style_zip(destination, tmp_path)
        return destination

    monkeypatch.setattr(download, "download_archive", fake_download)

    paths = download.ensure_fd001(tmp_path / "data")

    assert paths == [tmp_path / "data" / name for name in FD001_FILES]
    assert all(path.exists() for path in paths)


def test_primary_url_is_the_legacy_nasa_zip_with_a_zenodo_backup():
    assert download.DATA_URLS == (
        "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
        "https://zenodo.org/records/15346912/files/CMAPSSData.zip",
    )
    assert download.DATA_URL == download.DATA_URLS[0]


def test_ensure_fd001_uses_the_backup_when_the_primary_link_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_download(destination, url=None):
        calls.append(url)
        if url == download.DATA_URLS[0]:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"partial")
            raise requests.HTTPError("403 Client Error")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_fd001_zip(destination)
        return destination

    monkeypatch.setattr(download, "download_archive", fake_download)

    paths = download.ensure_fd001(tmp_path / "data")

    assert calls == list(download.DATA_URLS)
    assert paths == [tmp_path / "data" / name for name in FD001_FILES]
    assert (tmp_path / "data" / "train_FD001.txt").read_text() == "1 1\n"

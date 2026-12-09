"""Download the NASA C-MAPSS zip and extract the FD001 files."""

import io
from pathlib import Path, PurePosixPath
import zipfile

import requests

FD001_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
# The legacy NASA zip is a flat archive and matches the Zenodo mirror. The old
# S3 link returns 403. Some other copies wrap the files in a second zip, so
# extraction still searches nested archives.
DATA_URLS = (
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip",
)
DATA_URL = DATA_URLS[0]

MAX_NESTED_ZIPS = 3


def _read_fd001_members(archive: zipfile.ZipFile, depth: int = 0) -> dict[str, bytes] | None:
    """Return {filename: bytes} for the FD001 files, searching nested zips."""
    names = archive.namelist()
    members = {}
    for name in names:
        filename = PurePosixPath(name).name
        if filename in FD001_FILES and filename not in members:
            members[filename] = name
    if all(filename in members for filename in FD001_FILES):
        return {filename: archive.read(members[filename]) for filename in FD001_FILES}

    if depth >= MAX_NESTED_ZIPS:
        return None
    for name in names:
        # Skip macOS resource-fork entries such as __MACOSX/._CMAPSSData.zip.
        if not name.lower().endswith(".zip") or name.startswith("__MACOSX/"):
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
                found = _read_fd001_members(inner, depth + 1)
        except zipfile.BadZipFile:
            continue
        if found is not None:
            return found
    return None


def extract_fd001(archive_path: Path, destination: Path) -> list[Path]:
    with zipfile.ZipFile(archive_path) as archive:
        contents = _read_fd001_members(archive)
    if contents is None:
        raise FileNotFoundError(
            f"{archive_path} does not contain {', '.join(FD001_FILES)}, "
            "directly or inside a nested zip."
        )

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for filename in FD001_FILES:
        target = destination / filename
        target.write_bytes(contents[filename])
        written.append(target)
    return written


def download_archive(destination: Path, url: str = DATA_URL) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    return destination


def download_first_available(destination: Path, urls: tuple[str, ...] = DATA_URLS) -> Path:
    destination = Path(destination)
    errors = []
    for url in urls:
        try:
            return download_archive(destination, url)
        except requests.RequestException as error:
            errors.append(f"{url}: {error}")
            if destination.exists():
                destination.unlink()
    raise requests.HTTPError("Could not download CMAPSSData.zip. " + " | ".join(errors))


def ensure_fd001(data_dir: Path | str = "data") -> list[Path]:
    data_dir = Path(data_dir)
    expected = [data_dir / name for name in FD001_FILES]
    if all(path.exists() for path in expected):
        return expected

    archive = next(
        (
            candidate
            for candidate in (Path("CMAPSSData.zip"), data_dir / "CMAPSSData.zip")
            if candidate.exists()
        ),
        None,
    )
    if archive is None:
        archive = data_dir / "CMAPSSData.zip"
        download_first_available(archive)
    return extract_fd001(archive, data_dir)


def main() -> None:
    paths = ensure_fd001()
    print("FD001 files ready:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

"""Download the NASA C-MAPSS zip and extract the FD001 files."""

from pathlib import Path
import zipfile

import requests

FD001_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
DATA_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)


def extract_fd001(archive_path: Path, destination: Path) -> list[Path]:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        for filename in FD001_FILES:
            member = next(name for name in names if Path(name).name == filename)
            target = destination / filename
            target.write_bytes(archive.read(member))
            written.append(target)
    return written


def download_archive(destination: Path, url: str = DATA_URL) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    return destination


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
        download_archive(archive)
    return extract_fd001(archive, data_dir)


def main() -> None:
    paths = ensure_fd001()
    print("FD001 files ready:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

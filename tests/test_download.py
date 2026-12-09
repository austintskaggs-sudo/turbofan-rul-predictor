import zipfile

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

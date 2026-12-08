"""Read the official Fashion-MNIST IDX archives and create reproducible splits."""

import gzip
from hashlib import md5
from pathlib import Path
from shutil import copyfileobj
import struct
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


MIRRORS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
)
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
CLASSES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def verify_archive(path, filename):
    digest = md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKSUMS[filename]:
        raise ValueError(f"Fashion-MNIST checksum mismatch: {path}")


def read_idx(path, count, images):
    header_format = ">IIII" if images else ">II"
    expected_header = (2051, count, 28, 28) if images else (2049, count)
    with gzip.open(path, "rb") as source:
        header = source.read(struct.calcsize(header_format))
        if header != struct.pack(header_format, *expected_header):
            raise ValueError(f"Invalid Fashion-MNIST IDX header in {path}")
        data = np.frombuffer(source.read(), dtype=np.uint8)
    expected_size = count * 28 * 28 if images else count
    if data.size != expected_size:
        raise ValueError(f"Invalid Fashion-MNIST IDX data length in {path}")
    if images:
        return data.reshape(count, 1, 28, 28)
    if data.max() > 9:
        raise ValueError(f"Invalid Fashion-MNIST label in {path}")
    return data


def load_idx(directory, filename, count, images):
    path = directory / filename
    if path.is_file():
        verify_archive(path, filename)
        return read_idx(path, count, images)

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename}", flush=True)
    last_error = None
    for mirror in MIRRORS:
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as target:
                temporary_path = Path(target.name)
                with urlopen(mirror + filename, timeout=45) as response:
                    copyfileobj(response, target)
            verify_archive(temporary_path, filename)
            data = read_idx(temporary_path, count, images)
            temporary_path.replace(path)
            return data
        except (OSError, EOFError, ValueError) as error:
            last_error = error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise OSError(
        f"Could not download {filename}. Place the IDX .gz file in {directory}."
    ) from last_error


def load_fashion_mnist(directory, test=False):
    directory = Path(directory)
    prefix, count = ("t10k", 10_000) if test else ("train", 60_000)
    images = load_idx(directory, f"{prefix}-images-idx3-ubyte.gz", count, images=True)
    labels = load_idx(directory, f"{prefix}-labels-idx1-ubyte.gz", count, images=False)
    return images, labels


def stratified_split(labels, sample_count, rng):
    """Return exact-size sample indices and their complement."""
    groups = [rng.permutation(np.flatnonzero(labels == index)) for index in range(len(CLASSES))]
    quotas = np.array([len(group) for group in groups]) * sample_count / len(labels)
    counts = quotas.astype(int)
    remainder = sample_count - counts.sum()
    counts[np.argsort(-(quotas - counts), kind="stable")[:remainder]] += 1
    sample = np.concatenate([group[:count] for group, count in zip(groups, counts)])
    rest = np.concatenate([group[count:] for group, count in zip(groups, counts)])
    return rng.permutation(sample), rng.permutation(rest)


def prepare_training_data(directory, split_seed, quick=False):
    images, labels = load_fashion_mnist(directory)
    rng = np.random.default_rng(split_seed)
    val_ids, train_ids = stratified_split(labels, 5_000, rng)
    if quick:
        subset, _ = stratified_split(labels[train_ids], 2_048, rng)
        train_ids = train_ids[subset]
        subset, _ = stratified_split(labels[val_ids], 512, rng)
        val_ids = val_ids[subset]
    return (images[train_ids], labels[train_ids]), (images[val_ids], labels[val_ids])

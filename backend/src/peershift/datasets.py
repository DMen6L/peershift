"""Compatible 28x28 grayscale, ten-class datasets; no architecture conversion."""
from pathlib import Path

DATASETS = {'mnist': 'MNIST', 'fashion_mnist': 'FashionMNIST', 'kmnist': 'KMNIST'}
# Official project mirrors using HTTPS; torchvision's resource MD5s are retained.
HTTPS_MIRRORS = {
    'fashion_mnist': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
    'kmnist': 'https://codh.rois.ac.jp/kmnist/dataset/kmnist/',
}
RAW_FILES = ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte')


def cached(name, directory):
    if name not in DATASETS:
        return False
    return all((Path(directory)/DATASETS[name]/'raw'/filename).is_file() for filename in RAW_FILES)


def load(config, download=False):
    from torchvision import datasets
    from torchvision.transforms import ToTensor
    from torchvision.datasets.utils import download_and_extract_archive
    if config.dataset not in DATASETS:
        raise ValueError('Unsupported dataset')
    dataset = getattr(datasets, DATASETS[config.dataset])
    if download and config.dataset in HTTPS_MIRRORS:
        directory = Path(config.data_dir)/DATASETS[config.dataset]/'raw'
        # No mutation/subclassing of torchvision classes or their cache identities.
        for filename, md5 in dataset.resources:
            download_and_extract_archive(HTTPS_MIRRORS[config.dataset]+filename,
                download_root=str(directory), filename=filename, md5=md5)
        download = False
    return (dataset(config.data_dir, train=True, transform=ToTensor(), download=download),
            dataset(config.data_dir, train=False, transform=ToTensor(), download=download))

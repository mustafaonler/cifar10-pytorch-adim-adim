"""Projede kurduğumuz modeller (notebook'larda adım adım anlatılanların toplu hali)."""
from torch import nn


def tam_bagli_model():
    """3. adım: tam bağlı ağ (MLP)."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3072, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )


def cnn_model():
    """4. adım: basit evrişimli sinir ağı (CNN)."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),                                   # 32×32 → 16×16
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),                                   # 16×16 → 8×8
        nn.Flatten(),                                      # 64 × 8 × 8 = 4096
        nn.Linear(4096, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )


def _blok(giris, cikis):
    """Evrişim → BatchNorm → ReLU."""
    return [nn.Conv2d(giris, cikis, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU()]


def gelismis_cnn():
    """6. adım: BatchNorm + Dropout eklenmiş, biraz daha derin CNN."""
    return nn.Sequential(
        *_blok(3, 32), *_blok(32, 32), nn.MaxPool2d(2),        # 32 → 16
        *_blok(32, 64), *_blok(64, 64), nn.MaxPool2d(2),       # 16 → 8
        *_blok(64, 128), *_blok(128, 128), nn.MaxPool2d(2),    # 8 → 4
        nn.Flatten(),                                          # 128 × 4 × 4 = 2048
        nn.Dropout(0.3),
        nn.Linear(2048, 256), nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 10),
    )

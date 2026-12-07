"""CIFAR-10 veri hazırlama: 2. adımda adım adım yazdığımız kodun toplu hali.

Kullanım:
    from veri import veri_yukleyicileri, SINIFLAR_TR
    egitim, dogrulama, test = veri_yukleyicileri(batch=64)
"""
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, random_split

SINIFLAR_TR = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]

#1. adımda eğitim setinden hesaplanan kanal istatistikleri (R, G, B)
ORTALAMA = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def donusum():
    """Ham görüntü → tensör → normalize."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(ORTALAMA, STD),
    ])


def veri_yukleyicileri(batch=64, kok="data", dogrulama_boyutu=5000, tohum=42):
    """Eğitim, doğrulama ve test DataLoader'larını döndürür."""
    tam_egitim = torchvision.datasets.CIFAR10(root=kok, train=True, download=True, transform=donusum())
    test_seti = torchvision.datasets.CIFAR10(root=kok, train=False, download=True, transform=donusum())

    egitim_seti, dogrulama_seti = random_split(
        tam_egitim, [len(tam_egitim) - dogrulama_boyutu, dogrulama_boyutu],
        generator=torch.Generator().manual_seed(tohum))

    return (DataLoader(egitim_seti, batch_size=batch, shuffle=True),
            DataLoader(dogrulama_seti, batch_size=batch, shuffle=False),
            DataLoader(test_seti, batch_size=batch, shuffle=False))


def geri_al(t):
    """Normalize edilmiş (3, 32, 32) tensörü çizilebilir (32, 32, 3) diziye çevirir."""
    t = t.cpu() * torch.tensor(STD).view(3, 1, 1) + torch.tensor(ORTALAMA).view(3, 1, 1)
    return t.permute(1, 2, 0).clamp(0, 1).numpy()

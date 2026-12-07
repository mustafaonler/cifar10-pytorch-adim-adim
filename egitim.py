"""CIFAR-10 eğitim araçları: 3. adımda adım adım yazdığımız eğitim döngüsünün toplu hali.

Kullanım:
    from egitim import egit, degerlendir
    gecmis = egit(model, egitim_yukleyici, dogrulama_yukleyici, epoch_sayisi=15)
"""
import time

import torch
from torch import nn


@torch.no_grad()
def degerlendir(model, yukleyici, kayip_fn):
    """Modeli değiştirmeden bir veri seti üzerindeki ortalama kaybı ve doğruluğu ölçer."""
    model.eval()
    cihaz = next(model.parameters()).device
    toplam_kayip, dogru, adet = 0.0, 0, 0
    for x, y in yukleyici:
        x, y = x.to(cihaz), y.to(cihaz)
        cikti = model(x)
        toplam_kayip += kayip_fn(cikti, y).item() * len(y)
        dogru += (cikti.argmax(1) == y).sum().item()
        adet += len(y)
    return toplam_kayip / adet, dogru / adet


def egit_bir_epoch(model, yukleyici, kayip_fn, optimizer):
    """Eğitim setinin tamamını bir kez dolaşır; her pakette ağırlıkları günceller."""
    model.train()
    cihaz = next(model.parameters()).device
    toplam_kayip, dogru, adet = 0.0, 0, 0
    for x, y in yukleyici:
        x, y = x.to(cihaz), y.to(cihaz)
        cikti = model(x)                 # 1) tahmin et
        kayip = kayip_fn(cikti, y)       # 2) hatayı ölç
        optimizer.zero_grad()            # 3) önceki paketin gradyanlarını sil
        kayip.backward()                 # 4) geri yayılım: her ağırlığın hataya katkısı
        optimizer.step()                 # 5) ağırlıkları hatayı azaltacak yönde güncelle
        toplam_kayip += kayip.item() * len(y)
        dogru += (cikti.argmax(1) == y).sum().item()
        adet += len(y)
    return toplam_kayip / adet, dogru / adet


def egit(model, egitim_yukleyici, dogrulama_yukleyici, epoch_sayisi, lr=0.01):
    """Modeli eğitir, her epoch sonunda doğrulama setinde ölçer, geçmişi döndürür."""
    kayip_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    gecmis = {"egitim_kayip": [], "egitim_dogruluk": [], "dogrulama_kayip": [], "dogrulama_dogruluk": []}
    for epoch in range(1, epoch_sayisi + 1):
        bas = time.time()
        ek, ed = egit_bir_epoch(model, egitim_yukleyici, kayip_fn, optimizer)
        dk, dd = degerlendir(model, dogrulama_yukleyici, kayip_fn)
        for anahtar, deger in zip(gecmis, (ek, ed, dk, dd)):
            gecmis[anahtar].append(deger)
        print(f"Epoch {epoch:2d} | eğitim: kayıp {ek:.3f}, doğruluk %{ed * 100:4.1f} | "
              f"doğrulama: kayıp {dk:.3f}, doğruluk %{dd * 100:4.1f} | {time.time() - bas:4.1f} sn")
    return gecmis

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


def egit(model, egitim_yukleyici, dogrulama_yukleyici, epoch_sayisi, lr=0.01,
         kosinus=False, kayit_yolu=None):
    """Modeli eğitir, her epoch sonunda doğrulama setinde ölçer, geçmişi döndürür.

    kosinus=True   → öğrenme oranı eğitim boyunca kosinüs eğrisiyle yavaşça sıfıra iner (5. adım)
    kayit_yolu     → doğrulama doğruluğu en yüksek olan epoch'taki ağırlıklar bu dosyaya kaydedilir
    """
    kayip_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_sayisi) if kosinus else None
    gecmis = {"egitim_kayip": [], "egitim_dogruluk": [], "dogrulama_kayip": [], "dogrulama_dogruluk": []}
    en_iyi = -1.0
    for epoch in range(1, epoch_sayisi + 1):
        bas = time.time()
        ek, ed = egit_bir_epoch(model, egitim_yukleyici, kayip_fn, optimizer)
        dk, dd = degerlendir(model, dogrulama_yukleyici, kayip_fn)
        for anahtar, deger in zip(gecmis, (ek, ed, dk, dd)):
            gecmis[anahtar].append(deger)
        not_ = ""
        if kayit_yolu and dd > en_iyi:
            en_iyi = dd
            torch.save(model.state_dict(), kayit_yolu)
            not_ = " ← kaydedildi"
        print(f"Epoch {epoch:2d} | eğitim: kayıp {ek:.3f}, doğruluk %{ed * 100:4.1f} | "
              f"doğrulama: kayıp {dk:.3f}, doğruluk %{dd * 100:4.1f} | {time.time() - bas:4.1f} sn{not_}")
        if zamanlayici:
            zamanlayici.step()
    return gecmis


def egri_ciz(gecmis, baslik, dosya=None):
    """Eğitim ve doğrulama kayıp/doğruluk eğrilerini yan yana çizer."""
    import matplotlib.pyplot as plt
    epochlar = range(1, len(gecmis["egitim_kayip"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(epochlar, gecmis["egitim_kayip"], "o-", color="orange", label="Eğitim")
    axes[0].plot(epochlar, gecmis["dogrulama_kayip"], "o-", color="tab:blue", label="Doğrulama")
    axes[0].set_title("Kayıp (düşük = iyi)")
    axes[1].plot(epochlar, [d * 100 for d in gecmis["egitim_dogruluk"]], "o-", color="orange", label="Eğitim")
    axes[1].plot(epochlar, [d * 100 for d in gecmis["dogrulama_dogruluk"]], "o-", color="tab:blue", label="Doğrulama")
    axes[1].set_title("Doğruluk % (yüksek = iyi)")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
    plt.suptitle(baslik)
    plt.tight_layout()
    if dosya:
        plt.savefig(dosya, dpi=120)
    plt.show()

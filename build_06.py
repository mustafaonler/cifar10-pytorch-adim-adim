"""CIFAR-10 projesi - Adım 6 (Ezberlemeyle Mücadele) not defterini oluşturur."""
from nb_araci import defter_yaz

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 6: Ezberlemeyle (Overfitting) Mücadele

3\. ve 4. adımda aynı sorunu gördük: eğitim doğruluğu yükselmeye devam ederken doğrulama doğruluğu duruyor,
doğrulama kaybı artıyor. Model genel kuralları değil, **eğitim görüntülerinin kendisini** ezberliyor.

Bu adımda üç yöntem ekleyeceğiz:

| Yöntem | Fikir | Benzetme |
|---|---|---|
| **Veri artırma** | Her epoch'ta görüntülerin rastgele kaydırılmış/aynalanmış hallerini göster | Aynı soruyu farklı şekillerde sormak |
| **Dropout** | Eğitimde nöronların bir kısmını rastgele kapat | Takımda her gün farklı oyuncuları yedeğe almak: kimse tek bir yıldıza güvenemez |
| **Batch Normalization** | Her katmanın çıktısını da normalize et (2. adımdaki fikrin ağ içindeki hali) | Her istasyonda ölçeği yeniden ayarlamak |

Ayrıca 5. adımdaki **kosinüs zamanlayıcısını** kullanacağız.
''',

r'''
#Kütüphaneler
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from veri import veri_yukleyicileri, donusum, geri_al, SINIFLAR_TR
from egitim import egit, egri_ciz

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
''',

r'''#MD## 1. Veri artırma (data augmentation)

İki rastgele değişiklik kullanıyoruz:
- `RandomCrop(32, padding=4)`: görüntünün etrafına 4 piksel boşluk ekleyip rastgele bir 32×32 parça kesmek → **kaydırma**
- `RandomHorizontalFlip()`: %50 ihtimalle **aynalamak** (aynalanmış kedi hâlâ kedidir; ama dikey çevirmeyiz, ters kedi gerçekçi değil)

Aynı görüntü her epoch'ta farklı görünür, model 45.000 görüntüyü birebir ezberleyemez.
**Sadece eğitim setine** uygulanır (`veri.py` içinde doğrulama ve test seti sade kalır).
''',

r'''
#Aynı görüntünün 8 farklı rastgele versiyonu
ham = torchvision.datasets.CIFAR10(root="data", train=True, download=True)
artir = donusum(artirma=True)
torch.manual_seed(0)
fig, axes = plt.subplots(2, 9, figsize=(15, 3.8))
for satir, idx in enumerate([3, 7]):
    goruntu, etiket = ham[idx]
    axes[satir, 0].imshow(goruntu); axes[satir, 0].set_title(f"Orijinal\n({SINIFLAR_TR[etiket]})", fontsize=9)
    for j in range(8):
        axes[satir, j + 1].imshow(geri_al(artir(goruntu)))
        axes[satir, j + 1].set_title(f"versiyon {j + 1}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout(); plt.savefig("sonuclar/06_veri_artirma.png", dpi=120); plt.show()
''',

r'''#MD## 2. Dropout

`Dropout(0.3)`: eğitim sırasında her seferinde nöronların rastgele **%30'unu** sıfırlar (kalanları telafi için 1/0.7 ile büyütür).
Model tek bir nörona ya da tek bir ipucuna (örneğin "mavi arka plan = gemi") güvenemez, birçok farklı ipucu öğrenmek zorunda kalır.
**Değerlendirmede kapalıdır**: `model.eval()` dediğimizde tüm nöronlar çalışır. Bunu kendi gözümüzle görelim:
''',

r'''
#Dropout eğitim ve değerlendirme modunda
torch.manual_seed(1)
dropout = nn.Dropout(0.3)
x = torch.ones(12)
dropout.train(); print("Eğitim modu       :", dropout(x).numpy().round(2))
dropout.eval();  print("Değerlendirme modu:", dropout(x).numpy().round(2))
''',

r'''#MD## 3. Batch Normalization ve yeni model

2\. adımda **girişi** normalize etmenin eğitimi kolaylaştırdığını gördük. `BatchNorm2d` aynı işi **her evrişim katmanının
çıktısına** uygular: paketteki değerlerin ortalamasını 0, standart sapmasını 1 yapar (ardından öğrenilebilir bir ölçek ve kaydırma ekler).
Sonuç: eğitim daha kararlı olur, daha büyük öğrenme oranı (0.05) kullanabiliriz.

Yeni model 4. adımdaki CNN'e göre:
- her evrişimden sonra **BatchNorm**
- **bir blok daha** (128 filtre) → 32 → 16 → 8 → 4
- tam bağlı kısımda **Dropout**
''',

r'''
#Gelişmiş CNN
def blok(giris, cikis):
    return [nn.Conv2d(giris, cikis, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU()]

def gelismis_cnn():
    return nn.Sequential(
        *blok(3, 32), *blok(32, 32), nn.MaxPool2d(2),        # 32 → 16
        *blok(32, 64), *blok(64, 64), nn.MaxPool2d(2),       # 16 → 8
        *blok(64, 128), *blok(128, 128), nn.MaxPool2d(2),    # 8 → 4
        nn.Flatten(),                                        # 128 × 4 × 4 = 2048
        nn.Dropout(0.3),
        nn.Linear(2048, 256), nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 10),
    )

model = gelismis_cnn()
print(f"Parametre sayısı: {sum(p.numel() for p in model.parameters()):,}  (4. adımdaki CNN: 1,116,970)")
''',

r'''#MD## 4. Eğitim

Ayarlar: veri artırma açık, öğrenme oranı 0.05 + kosinüs zamanlayıcısı, **30 epoch**.
En iyi doğrulama sonucunu veren ağırlıkları `agirliklar/gelismis_cnn.pt` dosyasına kaydediyoruz.
''',

r'''
#30 epoch eğitim
egitim_y, dogrulama_y, _ = veri_yukleyicileri(batch=64, artirma=True)
torch.manual_seed(42)
model = gelismis_cnn().to(cihaz)
gecmis = egit(model, egitim_y, dogrulama_y, epoch_sayisi=30, lr=0.05, kosinus=True,
              kayit_yolu="agirliklar/gelismis_cnn.pt")
''',

r'''
#Öğrenme eğrileri ve 4. adımla karşılaştırma
egri_ciz(gecmis, "Gelişmiş CNN (veri artırma + BatchNorm + Dropout)", "sonuclar/06_ogrenme_egrileri.png")

with open("sonuclar/04_gecmis.json", encoding="utf-8") as f:
    cnn = json.load(f)["cnn"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ad, g, stil in [("CNN (4. adım)", cnn, "--"), ("Gelişmiş CNN (6. adım)", gecmis, "-")]:
    ep = range(1, len(g["egitim_kayip"]) + 1)
    axes[0].plot(ep, g["dogrulama_kayip"], stil, label=ad)
    axes[1].plot(ep, [d * 100 for d in g["dogrulama_dogruluk"]], stil, label=ad)
axes[0].set_title("Doğrulama kaybı"); axes[1].set_title("Doğrulama doğruluğu (%)")
for ax in axes:
    ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("sonuclar/06_karsilastirma.png", dpi=120); plt.show()

print(f"{'':<24}{'eğitim':>9}{'doğrulama':>11}{'fark':>8}")
for ad, g in [("CNN (son epoch)", cnn), ("Gelişmiş CNN (son epoch)", gecmis)]:
    e, d = g["egitim_dogruluk"][-1] * 100, g["dogrulama_dogruluk"][-1] * 100
    print(f"{ad:<24}{e:>8.1f}%{d:>10.1f}%{e - d:>7.1f}")
print(f"\nGelişmiş CNN en iyi doğrulama: %{max(gecmis['dogrulama_dogruluk']) * 100:.1f}")

with open("sonuclar/06_gecmis.json", "w", encoding="utf-8") as f:
    json.dump({"gelismis_cnn": gecmis}, f)
''',

r'''#MD## Özet

- **Veri artırma** modelin aynı görüntüyü ezberlemesini zorlaştırır.
- **Dropout** modelin tek bir ipucuna bağlanmasını engeller; değerlendirmede kapalıdır.
- **BatchNorm** katmanlar arasında normalizasyon yapar, eğitimi hızlandırır ve kararlı hale getirir.
- **Kosinüs zamanlayıcısı** sondaki küçük adımlarla ince ayar yapar.

Eğitim ve doğrulama eğrileri artık birbirine çok daha yakın: model ezberlemek yerine **genelliyor**.
Eğitim doğruluğunun bir süre doğrulamanın **altında** kalması normal: eğitimde model zorlaştırılmış (artırılmış,
dropout'lu) görüntülerle uğraşıyor, doğrulamada ise sade görüntülerle ve tüm nöronlarıyla çalışıyor.

**7. adımda** en iyi modeli hiç görmediği **test setiyle** sınava sokacağız.
''',
]

if __name__ == "__main__":
    defter_yaz(HUCRELER, "06_ezberleme.ipynb")

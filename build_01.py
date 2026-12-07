"""CIFAR-10 projesi - Adım 1 (Veriyi Tanıma) not defterini oluşturur."""
import nbformat as nbf

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 1: Veriyi Tanıma

Bir modeli eğitmeden önce **elimizdeki verinin ne olduğunu** gerçekten anlamamız gerekir.
Bu adımda şunları göreceğiz:

1. Veriyi indirmek ve kaç örnek olduğunu saymak
2. Bilgisayarın bir görüntüyü **nasıl gördüğü** (ipucu: sadece sayılar)
3. Her sınıftan örnek görüntüler
4. Sınıfların dengeli olup olmadığı
5. Renk kanallarının ortalaması ve standart sapması (Adım 2'de kullanacağız)
''',

r'''
#Kütüphaneler ve donanım kontrolü
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision

os.makedirs("sonuclar", exist_ok=True)

print("PyTorch sürümü    :", torch.__version__)
print("torchvision sürümü:", torchvision.__version__)
print("GPU kullanılabilir mi?:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU adı:", torch.cuda.get_device_name(0))
''',

r'''#MD## 1. Veriyi indirme

`torchvision.datasets.CIFAR10` veriyi Toronto Üniversitesi'nin sunucusundan bir kere indirir (~170 MB)
ve `data/` klasörüne kaydeder. Sonraki çalıştırmalarda tekrar indirmez.

- `train=True` → 50.000 görüntülük **eğitim** seti (model bunlarla öğrenir)
- `train=False` → 10.000 görüntülük **test** seti (modelin hiç görmediği, sınav için ayrılmış veri)

> Neden ayrı bir test seti? Bir öğrenciyi, çalıştığı soruların aynısıyla sınava sokarsak
> ezberleyip ezberlemediğini anlayamayız. Model için de aynısı geçerli.
''',

r'''
#Eğitim ve test setlerini indirme / yükleme
egitim_seti = torchvision.datasets.CIFAR10(root="data", train=True, download=True)
test_seti   = torchvision.datasets.CIFAR10(root="data", train=False, download=True)

SINIFLAR = egitim_seti.classes
SINIFLAR_TR = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]
print("Eğitim örneği sayısı:", len(egitim_seti))
print("Test örneği sayısı  :", len(test_seti))
for i, (en, tr) in enumerate(zip(SINIFLAR, SINIFLAR_TR)):
    print(f"  {i}: {en:<11} ({tr})")
''',

r'''#MD## 2. Bilgisayar bir görüntüyü nasıl görür?

Biz bir kurbağa görürüz; bilgisayar ise **32 × 32 × 3 = 3.072 tane sayı** görür.
Her piksel 3 sayıdan oluşur: **Kırmızı (R), Yeşil (G), Mavi (B)**. Her sayı 0 (hiç) ile 255 (tam) arasındadır.
''',

r'''
#Tek bir örneği inceleme
goruntu, etiket = egitim_seti[0]           # (PIL görüntüsü, sınıf numarası)
dizi = np.array(goruntu)                   # görüntüyü sayı dizisine çevir

print("Etiket (sayı)    :", etiket, "→", SINIFLAR_TR[etiket])
print("Dizinin şekli    :", dizi.shape, "  (yükseklik, genişlik, renk kanalı)")
print("Veri tipi        :", dizi.dtype)
print("En küçük / büyük :", dizi.min(), "/", dizi.max())
print("Toplam sayı adedi:", dizi.size)
print()
print("Sol üst köşedeki 5x5 pikselin KIRMIZI kanal değerleri:")
print(dizi[:5, :5, 0])
''',

r'''
#Aynı görüntüyü büyütüp renk kanallarına ayırarak gösterme
#Her kanalda: siyah = 0 (o renkten hiç yok), parlak = 255 (o renkten tam)
from matplotlib.colors import LinearSegmentedColormap
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
axes[0].imshow(dizi)
axes[0].set_title(f"Orijinal: {SINIFLAR_TR[etiket]}")
for i, (ad, renk) in enumerate([("Kırmızı (R)", "red"), ("Yeşil (G)", "lime"), ("Mavi (B)", "blue")]):
    cmap = LinearSegmentedColormap.from_list(ad, ["black", renk])
    axes[i + 1].imshow(dizi[:, :, i], cmap=cmap, vmin=0, vmax=255)
    axes[i + 1].set_title(f"{ad} kanalı")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("sonuclar/01_renk_kanallari.png", dpi=120)
plt.show()
''',

r'''#MD## 3. Her sınıftan örnekler

Her satır bir sınıf; her sınıftan rastgele 10 görüntü. Görüntülerin ne kadar **küçük ve bulanık** olduğuna,
ayrıca aynı sınıf içinde bile ne kadar **çeşitlilik** olduğuna dikkat et (farklı açılar, renkler, arka planlar).
Modelin işini zorlaştıran şey de bu.
''',

r'''
#10x10 örnek ızgarası
etiketler = np.array(egitim_seti.targets)
rng = np.random.default_rng(42)

fig, axes = plt.subplots(10, 10, figsize=(11, 12))
for sinif in range(10):
    secilenler = rng.choice(np.where(etiketler == sinif)[0], size=10, replace=False)
    for j, idx in enumerate(secilenler):
        ax = axes[sinif, j]
        ax.imshow(egitim_seti.data[idx])
        ax.axis("off")
    axes[sinif, 0].text(-4, 16, SINIFLAR_TR[sinif], ha="right", va="center", fontsize=11)
plt.tight_layout()
plt.savefig("sonuclar/01_ornek_izgara.png", dpi=120)
plt.show()
''',

r'''#MD## 4. Sınıflar dengeli mi?

Bir sınıftan çok fazla örnek olsaydı, model "hep o sınıfı tahmin et" gibi tembel bir strateji öğrenebilirdi.
(Önceki kredi kartı sorusunda bu sorunla karşılaşmıştın: dolandırıcılık örnekleri çok azdı.)
CIFAR-10'da durum nasıl?
''',

r'''
#Sınıf dağılımı
egitim_say = np.bincount(egitim_seti.targets, minlength=10)
test_say   = np.bincount(test_seti.targets, minlength=10)

for ad, e, t in zip(SINIFLAR_TR, egitim_say, test_say):
    print(f"{ad:<12} eğitim: {e:>5}   test: {t:>5}")

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(SINIFLAR_TR, egitim_say, color="#4C72B0")
ax.set_title("Eğitim setinde sınıf başına örnek sayısı")
ax.set_ylabel("Örnek sayısı")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("sonuclar/01_sinif_dagilimi.png", dpi=120)
plt.show()
''',

r'''#MD## 5. Renk kanallarının istatistikleri

Tüm eğitim setindeki pikselleri kanal kanal toplayıp **ortalama** ve **standart sapma** hesaplıyoruz.
Bu iki sayı Adım 2'deki **normalizasyon** için gerekli. Şimdilik sadece hesaplayıp not alalım.

Dikkat: Bu değerleri **sadece eğitim setinden** hesaplıyoruz. Test seti "sınav kâğıdı" gibidir;
ondan bilgi sızdırırsak modelin başarısını olduğundan iyi ölçmüş oluruz.
''',

r'''
#Kanal başına ortalama ve standart sapma (0-1 ölçeğinde)
veri = egitim_seti.data.astype(np.float32) / 255.0      # şekil: (50000, 32, 32, 3)
print("Tüm eğitim verisinin şekli:", egitim_seti.data.shape)

ORTALAMA = veri.mean(axis=(0, 1, 2))
STD      = veri.std(axis=(0, 1, 2))
print("Kanal ortalamaları (R, G, B):", ORTALAMA.round(4))
print("Kanal std sapmaları (R, G, B):", STD.round(4))
''',

r'''#MD## Özet ve düşünme soruları

**Öğrendiklerimiz**
- CIFAR-10: 50.000 eğitim + 10.000 test görüntüsü, 10 dengeli sınıf
- Bir görüntü bilgisayar için `(32, 32, 3)` şeklinde, 0–255 arası tam sayılardan oluşan bir dizidir
- Test seti modelden ve tüm hesaplamalardan uzak tutulur

**Kendine sor (cevapları bir sonraki adımda konuşacağız):**
1. Örnek ızgarasında birbirine en çok benzeyen iki sınıf hangileri? Sence model en çok hangilerini karıştıracak?
2. Hiç öğrenmeyen, rastgele tahmin yapan bir modelin doğruluğu yaklaşık yüzde kaç olur?
3. Piksel değerleri 0–255 arasında. Sinir ağına bu ham sayıları doğrudan vermenin bir sakıncası olabilir mi?
''',
]


def defter(hucreler):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "cifar10", "display_name": "Python (cifar10)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(h[3:]) if h.startswith("#MD") else nbf.v4.new_code_cell(h.strip("\n"))
                for h in hucreler]
    return nb


if __name__ == "__main__":
    nbf.write(defter(HUCRELER), "01_veriyi_tanima.ipynb")
    print("01_veriyi_tanima.ipynb oluşturuldu")

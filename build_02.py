"""CIFAR-10 projesi - Adım 2 (Ön İşleme ve DataLoader) not defterini oluşturur."""
import nbformat as nbf

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 2: Ön İşleme ve DataLoader

**1. adımda** veriyi indirdik ve tanıdık: 50.000 eğitim + 10.000 test görüntüsü, 10 dengeli sınıf.
Bir görüntü bilgisayar için `(32, 32, 3)` şeklinde, 0–255 arası sayılardan oluşan bir tablo.

**Bu adımda** ham veriyi modelin yiyebileceği hale getireceğiz:

1. `ToTensor` → sayıları 0–1 arasına küçültüp renk renk sıralamak
2. `Normalize` → her kanalı ortalaması 0, standart sapması 1 olacak şekilde ölçeklemek
3. Eğitim setinden bir **doğrulama (validation)** seti ayırmak
4. `DataLoader` → veriyi karıştırıp 64'lük paketler (batch) halinde modele vermek
''',

r'''
#Kütüphaneler ve sabitler
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, random_split

SINIFLAR_TR = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]

#1. adımda eğitim setinden hesapladığımız kanal istatistikleri (R, G, B)
ORTALAMA = (0.4914, 0.4822, 0.4465)
STD      = (0.2470, 0.2435, 0.2616)

ham_egitim = torchvision.datasets.CIFAR10(root="data", train=True, download=True)
goruntu, etiket = ham_egitim[0]          # 1. adımdaki kurbağa
print("Örnek:", SINIFLAR_TR[etiket])
''',

r'''#MD## 1. `ToTensor`: biçim dönüştürme

İki şey yapar: **(1)** her sayıyı 255'e böler, **(2)** sırayı "piksel piksel"den "renk renk"e çevirir.
Aynı pikselin (sol üst köşe) önce ve sonra nasıl yazıldığına bakalım.
''',

r'''
#ToTensor öncesi ve sonrası
ham = np.array(goruntu)
tensor = transforms.ToTensor()(goruntu)

print("ÖNCE  → tip:", type(ham).__name__, "| şekil:", ham.shape, "| veri tipi:", ham.dtype,
      "| aralık:", ham.min(), "-", ham.max())
print("SONRA → tip:", type(tensor).__name__, "| şekil:", tuple(tensor.shape), "| veri tipi:", tensor.dtype,
      f"| aralık: {tensor.min():.3f} - {tensor.max():.3f}")
print()
print("Sol üst piksel ÖNCE  (R, G, B):", ham[0, 0])
print("Sol üst piksel SONRA (R, G, B):", tensor[:, 0, 0].numpy().round(4))
print("Kontrol: 255'e bölünce       :", (ham[0, 0] / 255).round(4))
''',

r'''#MD## 2. `Normalize`: ölçekleme

Her kanal için `(x − ortalama) / std` hesaplanır. Artık değerler 0–1 arasında değil,
**0 etrafında** dağılır: ortalamadan koyu pikseller negatif, açık pikseller pozitif olur.
''',

r'''
#ToTensor + Normalize birlikte
donusum = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(ORTALAMA, STD),
])
norm = donusum(goruntu)

print("Normalize SONRA şekil:", tuple(norm.shape), f"| aralık: {norm.min():.3f} - {norm.max():.3f}")
print("Sol üst piksel (R, G, B):", norm[:, 0, 0].numpy().round(4))
r = tensor[0, 0, 0].item()
print(f"Kontrol (kırmızı): ({r:.4f} - {ORTALAMA[0]}) / {STD[0]} = {(r - ORTALAMA[0]) / STD[0]:.4f}")
''',

r'''#MD### Tüm veride etkisi: histogramlar

2.000 görüntünün bütün piksel değerlerini üç aşamada çizelim. Şeklin **aynı** kaldığına,
sadece yatay eksenin (ölçeğin) değiştiğine dikkat et. Normalizasyon bilgiyi değiştirmez, birimini değiştirir.
''',

r'''
#Üç aşamada piksel dağılımı
ornek = torch.from_numpy(ham_egitim.data[:2000]).float()          # (2000, 32, 32, 3), 0-255
asama1 = ornek
asama2 = ornek / 255.0
asama3 = (asama2 - torch.tensor(ORTALAMA)) / torch.tensor(STD)    # kanal kanal normalize

fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
basliklar = ["1) Ham (0–255)", "2) ToTensor sonrası (0–1)", "3) Normalize sonrası (ort. 0, std 1)"]
renkler = ["red", "green", "blue"]
for ax, veri, baslik in zip(axes, [asama1, asama2, asama3], basliklar):
    for k in range(3):
        ax.hist(veri[..., k].flatten().numpy(), bins=60, color=renkler[k], alpha=0.35, label="RGB"[k])
    ax.set_title(baslik)
    ax.set_yticks([])
axes[0].legend()
plt.tight_layout()
plt.savefig("sonuclar/02_histogramlar.png", dpi=120)
plt.show()

for ad, veri in zip(["Ham", "ToTensor", "Normalize"], [asama1, asama2, asama3]):
    print(f"{ad:<10} ortalama: {veri.mean():8.4f}   std: {veri.std():8.4f}")
''',

r'''#MD### Normalize edilmiş görüntü bozuk mu?

Normalize edilmiş tensörü doğrudan çizdirirsek garip görünür, çünkü çizim aracı 0–1 arası değer bekler.
Ama işlemi geri alırsak (`x · std + ortalama`) **birebir aynı** görüntü geri gelir. Hiç bilgi kaybolmamıştır.
''',

r'''
#Normalize işlemini geri alma
def geri_al(t):
    """Normalize edilmiş (3, 32, 32) tensörü çizilebilir (32, 32, 3) diziye çevirir."""
    t = t * torch.tensor(STD).view(3, 1, 1) + torch.tensor(ORTALAMA).view(3, 1, 1)
    return t.permute(1, 2, 0).clamp(0, 1).numpy()

fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
axes[0].imshow(ham)
axes[0].set_title("Orijinal")
axes[1].imshow(norm.permute(1, 2, 0).clamp(0, 1).numpy())
axes[1].set_title("Normalize (doğrudan çizilmiş)")
axes[2].imshow(geri_al(norm))
axes[2].set_title("Normalize → geri alınmış")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("sonuclar/02_normalize_geri_al.png", dpi=120)
plt.show()

fark = np.abs(geri_al(norm) - ham / 255.0).max()
print(f"Orijinal ile geri alınmış arasındaki en büyük fark: {fark:.7f}")
''',

r'''#MD## 3. Doğrulama (validation) seti ayırma

Elimizde artık **üç** set olacak:

| Set | Boyut | Ne için? |
|---|---|---|
| Eğitim | 45.000 | Model bunlarla öğrenir (ağırlıklar bunlara göre güncellenir) |
| Doğrulama | 5.000 | Eğitim sırasında "nasıl gidiyor?" diye kontrol ederiz; ayar seçimleri buna göre yapılır |
| Test | 10.000 | En sonda **bir kez** kullanılır: modelin gerçek notu |

> Neden test setiyle kontrol etmiyoruz? Ayarları test sonucuna bakarak değiştirirsek, farkında olmadan
> modeli test setine göre "ayarlamış" oluruz ve test notu artık tarafsız olmaz. Doğrulama seti bu işi üstlenir.

`random_split` ile rastgele ayırıyoruz. `generator` ile tohum (seed) sabitliyoruz ki her çalıştırmada aynı ayrım çıksın.
''',

r'''
#Dönüşümü uygulayarak veri setlerini yükleme ve ayırma
tam_egitim = torchvision.datasets.CIFAR10(root="data", train=True, download=True, transform=donusum)
test_seti  = torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=donusum)

egitim_seti, dogrulama_seti = random_split(tam_egitim, [45000, 5000],
                                           generator=torch.Generator().manual_seed(42))
print("Eğitim   :", len(egitim_seti))
print("Doğrulama:", len(dogrulama_seti))
print("Test     :", len(test_seti))

#Doğrulama setinde sınıflar hâlâ dengeli mi?
tum_etiketler = np.array(tam_egitim.targets)
dogrulama_say = np.bincount(tum_etiketler[dogrulama_seti.indices], minlength=10)
print("\nDoğrulama setinde sınıf başına örnek:")
for ad, s in zip(SINIFLAR_TR, dogrulama_say):
    print(f"  {ad:<9}: {s}")
''',

r'''#MD## 4. `DataLoader`: veriyi paketler halinde vermek

Model görüntüleri **tek tek** değil, **paketler (batch)** halinde görür. Neden?

- **Tek tek** verirsek: her güncelleme tek bir görüntüye göre yapılır, çok gürültülü ve yavaş olur.
  GPU da paralel çalışma gücünü kullanamaz.
- **Hepsini birden** verirsek: model ve ara hesaplamalar GPU belleğine sığmaz, ayrıca bir tam turda
  (epoch) sadece **bir** güncelleme yapılır.
- **64'lük paketler**: ikisinin ortası. Her pakette bir güncelleme → bir epoch'ta ~704 güncelleme.

`shuffle=True` her epoch'ta sırayı karıştırır. Karıştırmazsak model mesela arka arkaya hep aynı
sırayla görüntü görür ve bu sıraya alışabilir. Doğrulama ve test setlerinde sıra önemsiz olduğu için karıştırmıyoruz.
''',

r'''
#DataLoader'lar
BATCH = 64
egitim_yukleyici    = DataLoader(egitim_seti,    batch_size=BATCH, shuffle=True)
dogrulama_yukleyici = DataLoader(dogrulama_seti, batch_size=BATCH, shuffle=False)
test_yukleyici      = DataLoader(test_seti,      batch_size=BATCH, shuffle=False)

print("Bir epoch'taki paket sayısı:")
print("  Eğitim   :", len(egitim_yukleyici), f"(45000 / {BATCH} = {45000 / BATCH:.1f} → yukarı yuvarlanır)")
print("  Doğrulama:", len(dogrulama_yukleyici))
print("  Test     :", len(test_yukleyici))

#İlk paketi alıp inceleyelim
goruntuler, etiketler = next(iter(egitim_yukleyici))
print("\nBir paketteki görüntülerin şekli:", tuple(goruntuler.shape), " → (paket, kanal, yükseklik, genişlik)")
print("Bir paketteki etiketlerin şekli  :", tuple(etiketler.shape))
print("İlk 10 etiket:", etiketler[:10].tolist())
print("              ", [SINIFLAR_TR[i] for i in etiketler[:10]])
''',

r'''
#Paketteki ilk 32 görüntüyü etiketleriyle gösterme
fig, axes = plt.subplots(4, 8, figsize=(13, 7))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(geri_al(goruntuler[i]))
    ax.set_title(SINIFLAR_TR[etiketler[i]], fontsize=10)
    ax.axis("off")
plt.suptitle("Eğitim yükleyicisinden çıkan bir paket (karışık sırada)")
plt.tight_layout()
plt.savefig("sonuclar/02_ornek_paket.png", dpi=120)
plt.show()
''',

r'''#MD### Paketi GPU'ya göndermek

Model ekran kartında çalışacak. Bu yüzden her paketi de ekran kartının belleğine taşımamız gerekecek.
3. adımdaki eğitim döngüsünde her paket için bunu yapacağız.
''',

r'''
#Paketi GPU'ya taşıma
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
goruntuler_gpu = goruntuler.to(cihaz)
print("Önce :", goruntuler.device)
print("Sonra:", goruntuler_gpu.device)
''',

r'''#MD## Hepsini tek bir dosyada toplamak: `veri.py`

Bu adımda yazdığımız her şey (dönüşüm, ayırma, yükleyiciler) sonraki adımlarda **aynen** lazım olacak.
Her notebook'ta tekrar yazmamak için aynı kodu `veri.py` dosyasına koyduk. 3. adımdan itibaren tek satırla çağıracağız.
Aynı sonucu verdiğini kontrol edelim:
''',

r'''
#veri.py'deki fonksiyonun bu adımda yazdığımızla aynı sonucu verdiğini kontrol etme
from veri import veri_yukleyicileri

egt, dgr, tst = veri_yukleyicileri(batch=64)
print("Paket sayıları (eğitim, doğrulama, test):", len(egt), len(dgr), len(tst))
print("Doğrulama ayrımı aynı mı?:", egt.dataset.indices == egitim_seti.indices)
''',

r'''#MD## Özet

| Aşama | Önce | Sonra |
|---|---|---|
| `ToTensor` | `(32, 32, 3)`, tam sayı, 0–255 | `(3, 32, 32)`, ondalık, 0–1 |
| `Normalize` | 0–1 arası | ortalama ≈ 0, std ≈ 1 |
| Ayırma | 50.000 eğitim | 45.000 eğitim + 5.000 doğrulama |
| `DataLoader` | tek tek görüntüler | `(64, 3, 32, 32)` paketler, karışık sırada |

**Kendine sor:**
1. Ortalama ve standart sapmayı neden test setinden değil de eğitim setinden hesapladık?
2. Batch boyutunu 64 yerine 512 yapsaydık bir epoch'ta kaç güncelleme olurdu? Bunun iyi ve kötü yanı ne olabilir?
3. 3. adımda ilk modelimize bir paket vereceğiz. Model bu paket için ne çıktı üretmeli? (İpucu: 64 görüntü, 10 sınıf)
''',
]


def defter(hucreler):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "cifar10", "display_name": "Python (cifar10)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(h[3:]) if h.startswith("#MD") else nbf.v4.new_code_cell(h.strip("\n"))
                for h in hucreler]
    return nb


if __name__ == "__main__":
    nbf.write(defter(HUCRELER), "02_on_isleme.ipynb")
    print("02_on_isleme.ipynb oluşturuldu")

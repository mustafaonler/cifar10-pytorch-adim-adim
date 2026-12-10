"""CIFAR-10 projesi - Adım 4 (Evrişimli Sinir Ağı - CNN) not defterini oluşturur."""
from nb_araci import defter_yaz

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 4: Evrişimli Sinir Ağı (CNN)

**3. adımda gördüğümüz sorun:** Tam bağlı ağ pikselleri düz bir liste olarak görüyor. Pikselleri karıştırdığımızda
bile sonucu değişmedi (%53). Yani "hangi piksel hangisinin yanında" bilgisini hiç kullanmıyor.

**CNN'in fikri:** Görüntüye **3×3'lük küçük bir pencereyle (filtre)** bak ve bu pencereyi görüntünün üzerinde kaydır.
Her konumda pencere altındaki 9 komşu pikseli kendi ağırlıklarıyla çarpıp toplar. Böylece:

- **Komşuluk kullanılır:** filtre her seferinde yan yana duran piksellere bakar
- **Aynı desen her yerde aranır:** tek bir filtre (aynı 27 ağırlık) görüntünün her köşesinde kullanılır.
  Kedinin kulağı sol üstte de olsa sağ altta da olsa aynı filtre yakalar
- **Katman katman soyutlama:** ilk katmanlar kenar ve renk, sonrakiler köşe ve doku, en son katmanlar
  göz, tekerlek, kanat gibi parçaları yakalar
''',

r'''
#Kütüphaneler, veri ve cihaz
import os, json
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from veri import veri_yukleyicileri, SINIFLAR_TR, geri_al
from egitim import egit, egri_ciz

os.makedirs("agirliklar", exist_ok=True)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
egitim_y, dogrulama_y, test_y = veri_yukleyicileri(batch=64)
dx, dy = next(iter(dogrulama_y))
print("Cihaz:", cihaz)
''',

r'''#MD## 1. Bir filtre ne yapar? Elle yazılmış iki filtre

Önce filtreyi kendimiz yazalım. Aşağıdaki 3×3 filtre **dikey kenarları** bulur: solu koyu, sağı açık olan yerlerde
büyük sayı üretir. Çevrilmiş hali de **yatay kenarları** bulur. CNN'de bu sayıları biz yazmıyoruz, **model öğreniyor.**
''',

r'''
#Elle yazılmış kenar filtreleri
dikey = torch.tensor([[-1., 0., 1.],
                      [-2., 0., 2.],
                      [-1., 0., 1.]])
yatay = dikey.T
print("Dikey kenar filtresi:\n", dikey.numpy())

idx = (dy == 1).nonzero()[0].item()                        # paketteki ilk otomobil
gri = torch.tensor(geri_al(dx[idx]).mean(axis=2)).view(1, 1, 32, 32)
filtreler = torch.stack([dikey, yatay]).unsqueeze(1)       # (2 filtre, 1 kanal, 3, 3)
sonuc = F.conv2d(gri, filtreler, padding=1)                # filtreyi görüntü üzerinde kaydır

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
axes[0].imshow(geri_al(dx[idx])); axes[0].set_title("Orijinal")
axes[1].imshow(gri[0, 0], cmap="gray"); axes[1].set_title("Gri tonlu")
axes[2].imshow(sonuc[0, 0].abs(), cmap="gray"); axes[2].set_title("Dikey kenar filtresi")
axes[3].imshow(sonuc[0, 1].abs(), cmap="gray"); axes[3].set_title("Yatay kenar filtresi")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("sonuclar/04_kenar_filtreleri.png", dpi=120)
plt.show()
''',

r'''#MD## 2. CNN modelimiz

İki yeni katman türü var:

- `Conv2d(3, 32, 3)`: **32 farklı 3×3 filtre** (her biri 3 renk kanalına bakar: 3×3×3 = 27 ağırlık + 1 bias).
  Çıktı: her filtre için bir "özellik haritası" → 32 kanal. `padding=1` kenarlara boşluk ekleyerek boyutu korur.
- `MaxPool2d(2)`: 2×2'lik her bölgeden **en büyük** değeri alır → genişlik ve yükseklik yarıya iner.
  Önemli bilgiyi tutup boyutu küçültür; ayrıca nesnenin birkaç piksel kaymasına karşı modeli dayanıklı yapar.

Sonunda yine `Flatten` + `Linear` var: CNN kısmı "ne gördüm?" özelliklerini çıkarır, tam bağlı kısım karar verir.
''',

r'''
#CNN modeli
def cnn_model():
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

torch.manual_seed(42)
model = cnn_model().to(cihaz)

#Bir görüntünün katman katman şekil değişimi
x = dx[:1].to(cihaz)
print(f"{'Giriş':<10} → {tuple(x.shape)}")
for katman in model:
    x = katman(x)
    if not isinstance(katman, nn.ReLU):
        print(f"{katman.__class__.__name__:<10} → {tuple(x.shape)}")

toplam = sum(p.numel() for p in model.parameters())
print(f"\nCNN parametre sayısı : {toplam:,}")
print(f"MLP parametre sayısı : {1_707_274:,}  (3. adım)")
''',

r'''#MD## 3. Eğitim

3. adımla **aynı** ayarlar: SGD, öğrenme oranı 0.01, 15 epoch. Tek fark model.
En iyi doğrulama sonucunu veren epoch'un ağırlıklarını `agirliklar/cnn.pt` dosyasına kaydediyoruz (7. adımda kullanacağız).
''',

r'''
#15 epoch eğitim
torch.manual_seed(42)
model = cnn_model().to(cihaz)
gecmis = egit(model, egitim_y, dogrulama_y, epoch_sayisi=15, kayit_yolu="agirliklar/cnn.pt")
''',

r'''
#Öğrenme eğrileri ve MLP ile karşılaştırma
egri_ciz(gecmis, "CNN", "sonuclar/04_ogrenme_egrileri.png")

with open("sonuclar/03_gecmis.json", encoding="utf-8") as f:
    onceki = json.load(f)
epochlar = range(1, 16)
plt.figure(figsize=(8, 4))
plt.plot(epochlar, [d * 100 for d in onceki["mlp"]["dogrulama_dogruluk"]], "o-", label="MLP (3. adım)")
plt.plot(epochlar, [d * 100 for d in gecmis["dogrulama_dogruluk"]], "s-", label="CNN (4. adım)")
plt.title("Doğrulama doğruluğu (%)"); plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("sonuclar/04_mlp_cnn_karsilastirma.png", dpi=120); plt.show()

print(f"MLP en iyi doğrulama: %{max(onceki['mlp']['dogrulama_dogruluk']) * 100:.1f}")
print(f"CNN en iyi doğrulama: %{max(gecmis['dogrulama_dogruluk']) * 100:.1f}")
''',

r'''#MD## 4. Model neler öğrendi? İlk katmanın özellik haritaları

Eğitilmiş modelin ilk evrişim katmanındaki 32 filtreden 16'sının bir görüntü için ürettiği çıktılar.
Her biri görüntünün farklı bir özelliğine tepki veriyor: bazıları kenarlara, bazıları belirli renklere, bazıları arka plana.
Bu filtreleri **biz yazmadık**; model kayıpı azaltmak için kendisi öğrendi.
''',

r'''
#İlk evrişim katmanının çıktıları
model.load_state_dict(torch.load("agirliklar/cnn.pt"))
model.eval()
with torch.no_grad():
    haritalar = model[1](model[0](dx[idx:idx + 1].to(cihaz)))[0].cpu()   # Conv2d → ReLU

fig, axes = plt.subplots(2, 9, figsize=(15, 3.8))
axes[0, 0].imshow(geri_al(dx[idx])); axes[0, 0].set_title("Giriş")
axes[1, 0].axis("off")
for i in range(16):
    ax = axes[i // 8, i % 8 + 1]
    ax.imshow(haritalar[i], cmap="viridis")
    ax.set_title(f"filtre {i + 1}", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig("sonuclar/04_ozellik_haritalari.png", dpi=120)
plt.show()
''',

r'''#MD## 5. Deney: piksel karıştırma CNN'i de etkiler mi?

3. adımdaki deneyi tekrarlıyoruz. Bu sefer sonucun **düşmesini** bekliyoruz, çünkü CNN'in gücü tam olarak
komşu piksellerden geliyor. Pikseller karışınca komşuluk bozuluyor.
''',

r'''
#Pikselleri karıştırılmış görüntülerle CNN eğitimi (10 epoch)
class PikselKaristir(nn.Module):
    def __init__(self, tohum=0):
        super().__init__()
        g = torch.Generator().manual_seed(tohum)
        self.register_buffer("sira", torch.randperm(3 * 32 * 32, generator=g))

    def forward(self, x):
        n = x.shape[0]
        return x.reshape(n, -1)[:, self.sira].reshape(x.shape)

torch.manual_seed(42)
model_karisik = nn.Sequential(PikselKaristir(), cnn_model()).to(cihaz)
gecmis_karisik = egit(model_karisik, egitim_y, dogrulama_y, epoch_sayisi=10)
''',

r'''
#Dört sonucun karşılaştırması (ilk 10 epoch'taki en iyi doğrulama doğruluğu)
sonuc = {
    "MLP\nnormal": max(onceki["mlp"]["dogrulama_dogruluk"][:10]),
    "MLP\nkarıştırılmış": max(onceki["mlp_karisik"]["dogrulama_dogruluk"][:10]),
    "CNN\nnormal": max(gecmis["dogrulama_dogruluk"][:10]),
    "CNN\nkarıştırılmış": max(gecmis_karisik["dogrulama_dogruluk"]),
}
plt.figure(figsize=(8, 4))
cubuk = plt.bar(sonuc.keys(), [v * 100 for v in sonuc.values()],
                color=["#8da0cb", "#c6cfe6", "#66a61e", "#b8d98f"])
plt.bar_label(cubuk, fmt="%%%.1f")
plt.axhline(10, color="gray", ls=":")
plt.title("Piksel karıştırma deneyi: doğrulama doğruluğu (ilk 10 epoch)")
plt.ylim(0, 100); plt.tight_layout()
plt.savefig("sonuclar/04_karistirma_deneyi.png", dpi=120)
plt.show()
for k, v in sonuc.items():
    print(f"{k.replace(chr(10), ' '):<20}: %{v * 100:.1f}")

with open("sonuclar/04_gecmis.json", "w", encoding="utf-8") as f:
    json.dump({"cnn": gecmis, "cnn_karisik": gecmis_karisik}, f)
''',

r'''#MD## Özet

- **Evrişim (convolution):** küçük bir filtre görüntü üzerinde kayar, komşu piksellerden desen çıkarır.
  Aynı filtre her yerde kullanıldığı için CNN, MLP'den **daha az parametreyle** çok daha iyi sonuç verir.
- **Pooling:** boyutu yarıya indirir, en belirgin bilgiyi tutar.
- **Sonuç:** CNN, MLP'nin ~%53'lük sınırını büyük farkla geçti.
- **Karıştırma deneyi:** MLP karışık piksellerden etkilenmezken CNN belirgin şekilde düştü. Bu, CNN'in
  gerçekten **görüntünün yapısını** kullandığının kanıtı.

**Hâlâ çözülmemiş sorun:** Öğrenme eğrilerine bak. Eğitim doğruluğu %90'ların üstüne çıkarken doğrulama
geride kalıyor ve doğrulama kaybı yükseliyor: **ezberleme** CNN'de de var, hatta daha hızlı. 5. adımda eğitim ayarlarını,
6. adımda ezberlemeyle mücadele yöntemlerini göreceğiz.
''',
]

if __name__ == "__main__":
    defter_yaz(HUCRELER, "04_cnn.ipynb")

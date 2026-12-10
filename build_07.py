"""CIFAR-10 projesi - Adım 7 (Test Seti ile Son Değerlendirme) not defterini oluşturur."""
from nb_araci import defter_yaz

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 7: Son Değerlendirme

Şu ana kadar bütün kararları (model, öğrenme oranı, epoch sayısı...) **doğrulama setine** bakarak verdik.
**Test seti** (10.000 görüntü) en başta kenara ayrılmıştı ve hiçbir karar için kullanılmadı.
Şimdi modelleri **bir kez** test setiyle sınava sokuyoruz: bu, modelin hiç görmediği verideki gerçek notu.

Sonra sadece "yüzde kaç?" demekle kalmayıp **hangi sınıflarda, neden** yanıldığına bakacağız.
''',

r'''
#Kütüphaneler, test verisi ve kaydedilmiş modeller
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.metrics import confusion_matrix, classification_report
from veri import veri_yukleyicileri, SINIFLAR_TR, geri_al
from egitim import degerlendir
from modeller import cnn_model, gelismis_cnn

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
_, _, test_y = veri_yukleyicileri(batch=256)
kayip_fn = nn.CrossEntropyLoss()

modeller = {}
for ad, kur, dosya in [("CNN (4. adım)", cnn_model, "agirliklar/cnn.pt"),
                       ("Gelişmiş CNN (6. adım)", gelismis_cnn, "agirliklar/gelismis_cnn.pt")]:
    m = kur().to(cihaz)
    m.load_state_dict(torch.load(dosya, map_location=cihaz))
    modeller[ad] = m

print("Test seti:", len(test_y.dataset), "görüntü")
for ad, m in modeller.items():
    k, d = degerlendir(m, test_y, kayip_fn)
    print(f"{ad:<24} → test kaybı: {k:.3f}, test doğruluğu: %{d * 100:.2f}")
''',

r'''#MD## 1. Tüm test tahminlerini toplama

Bundan sonraki analizler en iyi model (Gelişmiş CNN) için. Her test görüntüsü için tahmin edilen sınıfı ve
modelin o tahmine ne kadar emin olduğunu (olasılık) kaydediyoruz.
''',

r'''
#En iyi modelin test seti tahminleri
model = modeller["Gelişmiş CNN (6. adım)"]
model.eval()
tum_olas, tum_gercek, tum_goruntu = [], [], []
with torch.no_grad():
    for x, y in test_y:
        tum_olas.append(torch.softmax(model(x.to(cihaz)), dim=1).cpu())
        tum_gercek.append(y)
        tum_goruntu.append(x)
olas = torch.cat(tum_olas)
gercek = torch.cat(tum_gercek).numpy()
goruntuler = torch.cat(tum_goruntu)
tahmin = olas.argmax(1).numpy()
print(f"Doğru: {(tahmin == gercek).sum():,} / {len(gercek):,}  → %{(tahmin == gercek).mean() * 100:.2f}")
''',

r'''#MD## 2. Sınıf bazında başarı

Toplam doğruluk her şeyi anlatmaz. Model bazı sınıflarda çok iyi, bazılarında zorlanıyor olabilir.
''',

r'''
#Her sınıfın kendi doğruluğu
sinif_dogruluk = [(tahmin[gercek == s] == s).mean() * 100 for s in range(10)]
sira = np.argsort(sinif_dogruluk)
plt.figure(figsize=(9, 4))
cubuk = plt.barh([SINIFLAR_TR[i] for i in sira], [sinif_dogruluk[i] for i in sira],
                 color=["#d95f02" if sinif_dogruluk[i] < 85 else "#1b9e77" for i in sira])
plt.bar_label(cubuk, fmt="%%%.1f", padding=3)
plt.xlim(0, 105); plt.title("Sınıf bazında test doğruluğu"); plt.tight_layout()
plt.savefig("sonuclar/07_sinif_dogruluk.png", dpi=120); plt.show()

print(classification_report(gercek, tahmin, target_names=SINIFLAR_TR, digits=3))
''',

r'''#MD## 3. Karışıklık matrisi (confusion matrix)

Satırlar **gerçek** sınıf, sütunlar **tahmin**. Köşegen (sol üstten sağ alta) doğru tahminler.
Köşegen dışındaki her kutu bir hata türü: örneğin "kedi" satırı, "köpek" sütunu = kedi olup köpek sanılan görüntüler.
Hücrelerde, o gerçek sınıfın yüzde kaçının oraya gittiği yazıyor.
''',

r'''
#Karışıklık matrisi
cm = confusion_matrix(gercek, tahmin)
cm_yuzde = cm / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cm_yuzde, cmap="Blues")
ax.set_xticks(range(10)); ax.set_xticklabels(SINIFLAR_TR, rotation=45, ha="right")
ax.set_yticks(range(10)); ax.set_yticklabels(SINIFLAR_TR)
ax.set_xlabel("Tahmin edilen"); ax.set_ylabel("Gerçek")
for i in range(10):
    for j in range(10):
        if cm_yuzde[i, j] >= 0.5:
            ax.text(j, i, f"{cm_yuzde[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if cm_yuzde[i, j] > 50 else "black")
plt.colorbar(im, ax=ax, label="% (satır bazında)")
ax.set_title("Karışıklık matrisi (test seti)")
plt.tight_layout(); plt.savefig("sonuclar/07_karisiklik_matrisi.png", dpi=120); plt.show()
''',

r'''#MD### En çok karıştırılan sınıf çiftleri

1\. adımda tahmin etmiştik: *kedi–köpek, otomobil–kamyon, geyik–at, uçak–gemi, uçak–kuş.* Bakalım haklı mıydık?
''',

r'''
#Köşegen dışındaki en büyük hatalar (iki yönü toplayarak)
ciftler = []
for i in range(10):
    for j in range(i + 1, 10):
        ciftler.append((cm[i, j] + cm[j, i], i, j))
ciftler.sort(reverse=True)
print("En çok karıştırılan 6 çift:")
for toplam, i, j in ciftler[:6]:
    print(f"  {SINIFLAR_TR[i]:>9} ↔ {SINIFLAR_TR[j]:<9}: {toplam:>4} hata "
          f"({SINIFLAR_TR[i]}→{SINIFLAR_TR[j]}: {cm[i, j]}, {SINIFLAR_TR[j]}→{SINIFLAR_TR[i]}: {cm[j, i]})")
''',

r'''#MD## 4. Model emin olduğu halde nerede yanıldı?

Yanlış tahminler arasından modelin **en emin olduklarını** seçelim. Bunlar genelde ya gerçekten zor,
ya bulanık, ya da modelin bir kestirmeye (arka plan, renk) kandığı görüntüler.
''',

r'''
#En emin olunan 16 yanlış tahmin
yanlis = np.where(tahmin != gercek)[0]
guven = olas[yanlis, tahmin[yanlis]].numpy()
secilen = yanlis[np.argsort(-guven)[:16]]
fig, axes = plt.subplots(2, 8, figsize=(16, 4.8))
for ax, i in zip(axes.ravel(), secilen):
    ax.imshow(geri_al(goruntuler[i]))
    ax.set_title(f"tahmin: {SINIFLAR_TR[tahmin[i]]} (%{olas[i, tahmin[i]] * 100:.0f})\ngerçek: {SINIFLAR_TR[gercek[i]]}",
                 fontsize=9, color="red")
    ax.axis("off")
plt.tight_layout(); plt.savefig("sonuclar/07_emin_yanlislar.png", dpi=120); plt.show()
''',

r'''#MD## 5. Yolculuğun özeti

Rastgele tahminden başlayıp her adımda neyin ne kadar katkı sağladığına bakalım.
(MLP'yi kaydetmediğimiz için onun için doğrulama sonucunu kullanıyoruz; diğerleri test sonucu.)
''',

r'''
#Tüm adımların karşılaştırması
with open("sonuclar/03_gecmis.json", encoding="utf-8") as f:
    mlp_dogrulama = max(json.load(f)["mlp"]["dogrulama_dogruluk"]) * 100
test_sonuclari = {ad: degerlendir(m, test_y, kayip_fn)[1] * 100 for ad, m in modeller.items()}

yolculuk = {"Rastgele\ntahmin": 10.0,
            "MLP\n(3. adım)*": mlp_dogrulama,
            "CNN\n(4. adım)": test_sonuclari["CNN (4. adım)"],
            "Gelişmiş CNN\n(6. adım)": test_sonuclari["Gelişmiş CNN (6. adım)"]}
plt.figure(figsize=(9, 4.5))
cubuk = plt.bar(yolculuk.keys(), yolculuk.values(), color=["#bbbbbb", "#8da0cb", "#66a61e", "#1b9e77"])
plt.bar_label(cubuk, fmt="%%%.1f")
plt.ylim(0, 100); plt.ylabel("Doğruluk (%)")
plt.title("CIFAR-10: adım adım ilerleme   (*MLP: doğrulama seti)")
plt.tight_layout(); plt.savefig("sonuclar/07_yolculuk.png", dpi=120); plt.show()
for k, v in yolculuk.items():
    print(f"{k.replace(chr(10), ' '):<26}: %{v:.1f}")
''',

r'''#MD## Proje özeti

| Adım | Ne öğrendik? |
|---|---|
| 1 | Görüntü bilgisayar için bir sayı tablosudur; veri dengeli, rastgele tahmin %10 |
| 2 | ToTensor, normalizasyon, eğitim/doğrulama/test ayrımı, DataLoader |
| 3 | Model, kayıp, geri yayılım, optimizer, epoch; MLP ~%53'te takıldı |
| 4 | CNN komşu piksellere bakar, aynı filtreyi her yerde kullanır → büyük sıçrama |
| 5 | Öğrenme oranı ve batch boyutu eğitimi nasıl etkiler; zamanlayıcı |
| 6 | Veri artırma, dropout, BatchNorm ile ezberleme azaldı |
| 7 | Test seti ile tarafsız ölçüm; karışıklık matrisi ile hataların analizi |

**Buradan sonra neler yapılabilir?**
- **Daha derin mimariler** (ör. ResNet): "kısayol bağlantıları" sayesinde çok daha derin ağlar eğitilebilir; CIFAR-10'da %95+.
- **Transfer öğrenme:** milyonlarca görüntüyle önceden eğitilmiş bir modeli alıp CIFAR-10'a uyarlamak.
- **Daha uzun eğitim** ve daha güçlü veri artırma yöntemleri.
''',
]

if __name__ == "__main__":
    defter_yaz(HUCRELER, "07_degerlendirme.ipynb")

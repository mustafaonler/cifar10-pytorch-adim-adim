"""CIFAR-10 projesi - Adım 3 (İlk Model ve Eğitim Döngüsü) not defterini oluşturur."""
import nbformat as nbf

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 3: İlk Model ve Eğitim Döngüsü

**Şu ana kadar:** Veriyi tanıdık (1. adım) ve `(64, 3, 32, 32)` paketler halinde, normalize edilmiş şekilde
modele vermeye hazırladık (2. adım).

**Bu adımda:**
1. En basit sinir ağını kuracağız: **tam bağlı ağ** (fully connected / MLP)
2. Eğitilmemiş modelin rastgele tahmin yaptığını (%10) göreceğiz
3. **Kayıp (loss)**, **geri yayılım (backpropagation)** ve **optimizer** kavramlarını tek bir adımda inceleyeceğiz
4. Modeli eğitip öğrenme eğrilerine bakacağız
5. Bu modelin neden yetersiz kaldığını bir deneyle göstereceğiz (4. adımdaki CNN'e hazırlık)
''',

r'''
#Kütüphaneler, veri ve cihaz
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from veri import veri_yukleyicileri, SINIFLAR_TR, geri_al

torch.manual_seed(42)                               # her çalıştırmada aynı başlangıç ağırlıkları
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
egitim_y, dogrulama_y, test_y = veri_yukleyicileri(batch=64)

goruntuler, etiketler = next(iter(egitim_y))
print("Cihaz:", cihaz)
print("Bir paket:", tuple(goruntuler.shape))
''',

r'''#MD## 1. Tam bağlı ağ (MLP)

Tam bağlı ağ görüntünün "görüntü" olduğunu bilmez. Önce 3 × 32 × 32'lik görüntüyü **3.072 uzunluğunda
düz bir listeye** çevirir (`Flatten`). Sonra katman katman hesap yapar:

- `Linear(3072, 512)`: 512 nöron. Her nöron **3.072 girişin hepsini** ağırlıklarla çarpıp toplar (+ bir sabit, *bias*).
- `ReLU`: negatif sayıları 0 yapar, pozitifleri olduğu gibi bırakır. Bu basit kıvrım olmasa üst üste
  koyduğumuz katmanlar matematiksel olarak tek bir katmana eşit olurdu; ağ karmaşık şeyler öğrenemezdi.
- Son katman `Linear(256, 10)`: **10 sınıfın her biri için bir puan** üretir. En yüksek puan = tahmin.
''',

r'''
#Düzleştirme (Flatten) ne yapıyor?
duz = nn.Flatten()(goruntuler)
print("Önce :", tuple(goruntuler.shape), " → (paket, kanal, yükseklik, genişlik)")
print("Sonra:", tuple(duz.shape), "      → (paket, 3×32×32 = 3072 sayı)")
''',

r'''
#Modeli tanımlama
def tam_bagli_model():
    return nn.Sequential(
        nn.Flatten(),                       # (64, 3, 32, 32) → (64, 3072)
        nn.Linear(3072, 512), nn.ReLU(),    # 1. gizli katman
        nn.Linear(512, 256),  nn.ReLU(),    # 2. gizli katman
        nn.Linear(256, 10),                 # çıkış: 10 sınıf için 10 puan
    )

model = tam_bagli_model().to(cihaz)
print(model)
print()
toplam = 0
for ad, p in model.named_parameters():
    print(f"{ad:<10} şekil: {str(tuple(p.shape)):<12} sayı: {p.numel():>9,}")
    toplam += p.numel()
print(f"{'TOPLAM':<10} {'':<19} {toplam:>9,}  ← modelin öğreneceği sayı adedi")
''',

r'''#MD## 2. Eğitilmemiş model ne yapıyor?

Ağırlıklar şu an **rastgele**. Modele bir paket verelim ve çıktısına bakalım.
2. adımdaki son sorunun cevabı burada: 64 görüntü × 10 sınıf → çıktı `(64, 10)`.

Çıktıdaki ham puanlara **logit** denir. `softmax` bunları toplamı 1 olan olasılıklara çevirir.
''',

r'''
#Eğitilmemiş modelin bir paket için çıktısı
with torch.no_grad():                       # sadece bakıyoruz, öğrenme yok
    cikti = model(goruntuler.to(cihaz))
olasilik = torch.softmax(cikti, dim=1)

print("Çıktı şekli:", tuple(cikti.shape))
print("\n1. görüntünün 10 puanı (logit)  :", cikti[0].cpu().numpy().round(3))
print("1. görüntünün olasılıkları (%)  :", (olasilik[0].cpu().numpy() * 100).round(1))
print("Olasılıkların toplamı           :", round(olasilik[0].sum().item(), 4))
print("\nTahmin :", SINIFLAR_TR[cikti[0].argmax().item()])
print("Gerçek :", SINIFLAR_TR[etiketler[0].item()])
''',

r'''#MD## 3. Kayıp (loss): model ne kadar yanılıyor?

Sınıflandırmada **Cross-Entropy** kaybını kullanırız. Fikir basit:
**modelin doğru sınıfa verdiği olasılığa bakılır.** Kayıp = `−log(o olasılık)`.

- Doğru sınıfa %90 vermiş → küçük kayıp
- %10 vermiş (rastgele tahmin) → `−log(0.1) = 2.30`
- %1 vermiş (emin ve yanlış) → büyük kayıp

Eğitimin amacı bu sayıyı küçültmek.
''',

r'''
#Cross-entropy kaybını elle anlamak
for p in [0.9, 0.5, 0.1, 0.01]:
    print(f"Doğru sınıfa verilen olasılık %{p * 100:>4.0f} → kayıp = -log({p}) = {-np.log(p):.3f}")

kayip_fn = nn.CrossEntropyLoss()
kayip = kayip_fn(cikti, etiketler.to(cihaz))
print(f"\nEğitilmemiş modelin bu paketteki kaybı: {kayip.item():.3f}")
print(f"Rastgele tahmin beklentisi -log(1/10) : {np.log(10):.3f}")
''',

r'''#MD### Bütün doğrulama setinde ölçüm

`degerlendir` fonksiyonu doğrulama setindeki 5.000 görüntünün hepsini modelden geçirir,
ortalama kaybı ve doğruluğu hesaplar. Modeli **değiştirmez**, sadece ölçer.
''',

r'''
#Değerlendirme fonksiyonu
@torch.no_grad()
def degerlendir(model, yukleyici, kayip_fn):
    model.eval()
    cihaz = next(model.parameters()).device
    toplam_kayip, dogru, adet = 0.0, 0, 0
    for x, y in yukleyici:
        x, y = x.to(cihaz), y.to(cihaz)
        cikti = model(x)
        toplam_kayip += kayip_fn(cikti, y).item() * len(y)
        dogru += (cikti.argmax(1) == y).sum().item()     # tahmin == gerçek olanları say
        adet += len(y)
    return toplam_kayip / adet, dogru / adet

k, d = degerlendir(model, dogrulama_y, kayip_fn)
print(f"Eğitilmemiş model → doğrulama kaybı: {k:.3f}, doğruluk: %{d * 100:.1f}")
print("Beklenti           → kayıp ≈ 2.30,    doğruluk ≈ %10")
''',

r'''#MD## 4. Tek bir öğrenme adımı: içeride ne oluyor?

Öğrenme 5 satırdan ibarettir:

```
cikti = model(x)            # 1) tahmin et
kayip = kayip_fn(cikti, y)  # 2) hatayı ölç
optimizer.zero_grad()       # 3) önceki adımdan kalan gradyanları sil
kayip.backward()            # 4) GERİ YAYILIM: her ağırlık için "bunu biraz artırsam kayıp ne kadar değişir?" (gradyan)
optimizer.step()            # 5) her ağırlığı gradyanın TERSİ yönünde biraz kaydır
```

5\. satırdaki "biraz" = **öğrenme oranı (learning rate)**. Biz 0.01 kullanıyoruz:
`yeni ağırlık = eski ağırlık − 0.01 × gradyan`

Optimizer olarak **SGD** (Stochastic Gradient Descent) kullanıyoruz. `momentum=0.9` ise yokuştan
yuvarlanan bir bilye gibi önceki adımların yönünü de hatırlamasını sağlar; daha hızlı ve dengeli ilerler.

Şimdi tek bir paket üzerinde bu adımı yapıp ağırlıkların ve kaybın nasıl değiştiğine bakalım.
''',

r'''
#Tek bir öğrenme adımını yakından izleme
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
x, y = goruntuler.to(cihaz), etiketler.to(cihaz)
agirlik = model[1].weight                                # 1. gizli katmanın ağırlıkları

model.train()
once = agirlik[0, :5].detach().clone()
cikti = model(x)                                         # 1) tahmin
kayip = kayip_fn(cikti, y)                               # 2) hata
optimizer.zero_grad()                                    # 3) gradyanları sıfırla
kayip.backward()                                         # 4) geri yayılım
gradyan = agirlik.grad[0, :5].detach().clone()
optimizer.step()                                         # 5) güncelle
sonra = agirlik[0, :5].detach().clone()

print("İlk nöronun ilk 5 ağırlığı")
print("  önce          :", once.cpu().numpy().round(6))
print("  gradyan       :", gradyan.cpu().numpy().round(6))
print("  önce − 0.01×g :", (once - 0.01 * gradyan).cpu().numpy().round(6))
print("  sonra         :", sonra.cpu().numpy().round(6), " ← aynı!")
with torch.no_grad():
    yeni_kayip = kayip_fn(model(x), y).item()
print(f"\nAynı paketteki kayıp: {kayip.item():.4f} → {yeni_kayip:.4f}  (tek adımda azaldı)")
''',

r'''#MD## 5. Eğitim döngüsü

Tek adımı **her paket için** tekrarlarsak bir **epoch** olur (704 paket = 704 güncelleme).
Her epoch'tan sonra doğrulama setinde ölçüm yaparız. Bunu 15 epoch boyunca tekrarlayacağız.

> Bu fonksiyonların aynısı `egitim.py` dosyasında da var; 4. adımdan itibaren oradan çağıracağız.
''',

r'''
#Eğitim fonksiyonları
import time

def egit_bir_epoch(model, yukleyici, kayip_fn, optimizer):
    model.train()
    cihaz = next(model.parameters()).device
    toplam_kayip, dogru, adet = 0.0, 0, 0
    for x, y in yukleyici:
        x, y = x.to(cihaz), y.to(cihaz)
        cikti = model(x)                 # 1) tahmin et
        kayip = kayip_fn(cikti, y)       # 2) hatayı ölç
        optimizer.zero_grad()            # 3) önceki paketin gradyanlarını sil
        kayip.backward()                 # 4) geri yayılım
        optimizer.step()                 # 5) güncelle
        toplam_kayip += kayip.item() * len(y)
        dogru += (cikti.argmax(1) == y).sum().item()
        adet += len(y)
    return toplam_kayip / adet, dogru / adet


def egit(model, egitim_yukleyici, dogrulama_yukleyici, epoch_sayisi, lr=0.01):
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
''',

r'''
#Yepyeni (eğitilmemiş) bir modelle 15 epoch eğitim
torch.manual_seed(42)
model = tam_bagli_model().to(cihaz)
gecmis = egit(model, egitim_y, dogrulama_y, epoch_sayisi=15)
''',

r'''#MD## 6. Öğrenme eğrileri

Sarı = eğitim seti, mavi = doğrulama seti. İki eğri arasındaki farka dikkat et.
''',

r'''
#Kayıp ve doğruluk eğrileri
def egri_ciz(gecmis, baslik, dosya):
    epochlar = range(1, len(gecmis["egitim_kayip"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(epochlar, gecmis["egitim_kayip"], "o-", color="orange", label="Eğitim")
    axes[0].plot(epochlar, gecmis["dogrulama_kayip"], "o-", color="tab:blue", label="Doğrulama")
    axes[0].set_title("Kayıp (düşük = iyi)"); axes[0].set_xlabel("Epoch")
    axes[1].plot(epochlar, [d * 100 for d in gecmis["egitim_dogruluk"]], "o-", color="orange", label="Eğitim")
    axes[1].plot(epochlar, [d * 100 for d in gecmis["dogrulama_dogruluk"]], "o-", color="tab:blue", label="Doğrulama")
    axes[1].axhline(10, color="gray", ls="--", label="Rastgele tahmin (%10)")
    axes[1].set_title("Doğruluk % (yüksek = iyi)"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)
    plt.suptitle(baslik)
    plt.tight_layout()
    plt.savefig(dosya, dpi=120)
    plt.show()

egri_ciz(gecmis, "Tam bağlı ağ (MLP)", "sonuclar/03_ogrenme_egrileri.png")
en_iyi = int(np.argmax(gecmis["dogrulama_dogruluk"]))
print(f"En iyi doğrulama doğruluğu: %{gecmis['dogrulama_dogruluk'][en_iyi] * 100:.1f} (epoch {en_iyi + 1})")
print(f"Son epoch → eğitim: %{gecmis['egitim_dogruluk'][-1] * 100:.1f}, doğrulama: %{gecmis['dogrulama_dogruluk'][-1] * 100:.1f}")
''',

r'''
#Modelin doğrulama setinden 16 görüntü için tahminleri (yeşil = doğru, kırmızı = yanlış)
dx, dy = next(iter(dogrulama_y))
model.eval()
with torch.no_grad():
    olas = torch.softmax(model(dx.to(cihaz)), dim=1).cpu()
fig, axes = plt.subplots(2, 8, figsize=(15, 4.6))
for i, ax in enumerate(axes.ravel()):
    tahmin = olas[i].argmax().item()
    ax.imshow(geri_al(dx[i]))
    ax.set_title(f"tahmin: {SINIFLAR_TR[tahmin]} (%{olas[i, tahmin] * 100:.0f})\ngerçek: {SINIFLAR_TR[dy[i]]}",
                 fontsize=9, color="green" if tahmin == dy[i] else "red")
    ax.axis("off")
plt.tight_layout()
plt.savefig("sonuclar/03_ornek_tahminler.png", dpi=120)
plt.show()
''',

r'''#MD## 7. Deney: Tam bağlı ağ görüntüyü gerçekten "görüyor" mu?

Bütün görüntülerdeki pikselleri **aynı rastgele sırayla** karıştıralım. İnsan için görüntüler anlamsız
gürültüye dönecek. Peki aynı tam bağlı ağı bu karışık görüntülerle eğitirsek ne olur?
''',

r'''
#Pikselleri sabit bir rastgele sırayla karıştıran katman
class PikselKaristir(nn.Module):
    def __init__(self, tohum=0):
        super().__init__()
        g = torch.Generator().manual_seed(tohum)
        self.register_buffer("sira", torch.randperm(3 * 32 * 32, generator=g))   # her görüntüde AYNI sıra

    def forward(self, x):
        n = x.shape[0]
        return x.reshape(n, -1)[:, self.sira].reshape(x.shape)

karistir = PikselKaristir()
fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for i in range(8):
    axes[0, i].imshow(geri_al(goruntuler[i])); axes[0, i].set_title(SINIFLAR_TR[etiketler[i]], fontsize=10)
    axes[1, i].imshow(geri_al(karistir(goruntuler[i:i + 1])[0]))
for ax in axes.ravel():
    ax.axis("off")
axes[0, 0].text(-6, 16, "Orijinal", ha="right", va="center", fontsize=11)
axes[1, 0].text(-6, 16, "Karıştırılmış", ha="right", va="center", fontsize=11)
plt.tight_layout()
plt.savefig("sonuclar/03_karistirilmis_pikseller.png", dpi=120)
plt.show()
''',

r'''
#Aynı tam bağlı ağı karıştırılmış görüntülerle eğitme
torch.manual_seed(42)
model_karisik = nn.Sequential(PikselKaristir(), tam_bagli_model()).to(cihaz)
gecmis_karisik = egit(model_karisik, egitim_y, dogrulama_y, epoch_sayisi=15)
''',

r'''
#İki modelin doğrulama doğruluğunu karşılaştırma
epochlar = range(1, 16)
plt.figure(figsize=(8, 4))
plt.plot(epochlar, [d * 100 for d in gecmis["dogrulama_dogruluk"]], "o-", label="Normal görüntüler")
plt.plot(epochlar, [d * 100 for d in gecmis_karisik["dogrulama_dogruluk"]], "s--", label="Pikselleri karıştırılmış")
plt.axhline(10, color="gray", ls=":", label="Rastgele (%10)")
plt.title("Tam bağlı ağ: doğrulama doğruluğu (%)")
plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("sonuclar/03_karistirma_deneyi.png", dpi=120)
plt.show()
print(f"Normal       → en iyi doğrulama: %{max(gecmis['dogrulama_dogruluk']) * 100:.1f}")
print(f"Karıştırılmış → en iyi doğrulama: %{max(gecmis_karisik['dogrulama_dogruluk']) * 100:.1f}")

#4. adımda CNN ile karşılaştırmak için sonuçları kaydet
with open("sonuclar/03_gecmis.json", "w", encoding="utf-8") as f:
    json.dump({"mlp": gecmis, "mlp_karisik": gecmis_karisik}, f)
''',

r'''#MD## Özet

**Öğrendiklerimiz**
- Model = katmanlar + öğrenilecek sayılar (bizimkinde 1,7 milyon ağırlık)
- Eğitilmemiş model rastgele tahmin yapar: kayıp ≈ 2.30, doğruluk ≈ %10
- Öğrenme = **tahmin → kayıp → geri yayılım → güncelleme** döngüsünün binlerce kez tekrarı
- Tam bağlı ağ %10'dan yaklaşık %50'lere çıktı: gerçekten öğreniyor

**İki sorun gördük**
1. **Ezberleme (overfitting):** Eğitim doğruluğu artmaya devam ederken doğrulama doğruluğu durdu,
   doğrulama kaybı ise yükselmeye başladı. Model genel kuralları değil, eğitim görüntülerini ezberliyor.
2. **Komşuluk körlüğü:** Pikselleri karıştırınca sonuç neredeyse hiç değişmedi. Demek ki tam bağlı ağ
   "bu piksel şunun yanında" bilgisini hiç kullanmıyor. Oysa bir kulağı, tekerleği, kanadı oluşturan şey
   tam olarak yan yana duran piksellerdir.

**4. adımda** bu ikinci sorunu çözen **evrişimli sinir ağını (CNN)** kuracağız: komşu piksellere bakan,
aynı küçük deseni görüntünün her yerinde arayan bir yapı.
''',
]


def defter(hucreler):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "cifar10", "display_name": "Python (cifar10)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(h[3:]) if h.startswith("#MD") else nbf.v4.new_code_cell(h.strip("\n"))
                for h in hucreler]
    return nb


if __name__ == "__main__":
    nbf.write(defter(HUCRELER), "03_ilk_model.ipynb")
    print("03_ilk_model.ipynb oluşturuldu")

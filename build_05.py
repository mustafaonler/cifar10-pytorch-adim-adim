"""CIFAR-10 projesi - Adım 5 (Eğitim Ayarları: Öğrenme Oranı ve Batch Boyutu) not defterini oluşturur."""
from nb_araci import defter_yaz

HUCRELER = [
r'''#MD# CIFAR-10 · Adım 5: Eğitim Ayarları (Hiperparametreler)

Modelin **kendisinin öğrendiği** sayılar var (ağırlıklar), bir de **bizim seçtiğimiz** ayarlar var.
İkincilere **hiperparametre** denir. En önemlileri:

| Hiperparametre | Şimdiye kadar | Ne belirler? |
|---|---|---|
| Öğrenme oranı (learning rate) | 0.01 | Her güncellemede ağırlıklar ne kadar büyük adım atar |
| Batch boyutu | 64 | Her güncellemede kaç görüntüye bakılır |
| Epoch sayısı | 15 | Eğitim seti kaç kez dolaşılır (3. adımda konuştuk) |

Hiperparametreleri **doğrulama setine** bakarak seçeriz (test setine asla).
Bu adımda 4. adımdaki CNN ile kısa (5 epoch'luk) deneyler yapacağız.
''',

r'''
#Kütüphaneler
import time, json
import matplotlib.pyplot as plt
import torch
from veri import veri_yukleyicileri
from egitim import egit
from modeller import cnn_model

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
egitim_y, dogrulama_y, _ = veri_yukleyicileri(batch=64)
EPOCH = 5
''',

r'''#MD## 1. Öğrenme oranı

Sisli bir dağdan en alçak noktaya inmeye çalıştığını düşün. Gradyan sana **hangi yönün aşağı olduğunu** söyler,
öğrenme oranı ise **adımının ne kadar büyük olacağını**.

- **Çok büyük** (0.1): vadinin üzerinden atlarsın, bir sağa bir sola savrulursun, hatta yukarı çıkabilirsin
- **Uygun** (0.01): makul hızla iner, vadiye yerleşirsin
- **Çok küçük** (0.001): doğru yöne gidersin ama çok yavaş; 5 epoch'ta yolun başında kalırsın
''',

r'''
#Üç farklı öğrenme oranıyla 5'er epoch eğitim
lr_sonuclari = {}
for lr in [0.1, 0.01, 0.001]:
    print(f"\n===== Öğrenme oranı: {lr} =====")
    torch.manual_seed(42)
    model = cnn_model().to(cihaz)
    lr_sonuclari[lr] = egit(model, egitim_y, dogrulama_y, epoch_sayisi=EPOCH, lr=lr)
''',

r'''
#Karşılaştırma grafikleri
epochlar = range(1, EPOCH + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for lr, g in lr_sonuclari.items():
    axes[0].plot(epochlar, g["egitim_kayip"], "o-", label=f"lr = {lr}")
    axes[1].plot(epochlar, [d * 100 for d in g["dogrulama_dogruluk"]], "o-", label=f"lr = {lr}")
axes[0].set_title("Eğitim kaybı"); axes[1].set_title("Doğrulama doğruluğu (%)")
axes[1].axhline(10, color="gray", ls=":", label="Rastgele (%10)")
for ax in axes:
    ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("sonuclar/05_ogrenme_orani.png", dpi=120); plt.show()

for lr, g in lr_sonuclari.items():
    print(f"lr = {lr:<6} → 5. epoch doğrulama: %{g['dogrulama_dogruluk'][-1] * 100:.1f}")
''',

r'''#MD## 2. Batch boyutu

2. adımdaki soruyu hatırla: *Batch 64 yerine 512 olsaydı bir epoch'ta kaç güncelleme olurdu?*
''',

r'''
#Batch boyutuna göre bir epoch'taki güncelleme sayısı
import math
for b in [16, 64, 512, 45000]:
    print(f"batch = {b:>5} → bir epoch'ta {math.ceil(45000 / b):>5} güncelleme")
''',

r'''#MD### Deney: batch 64 ve batch 512 (aynı öğrenme oranı, aynı epoch sayısı)

Büyük batch'te her güncelleme daha "doğru" yönü gösterir (512 görüntünün ortalaması), ama bir epoch'ta
8 kat **daha az** güncelleme yapılır. Aynı sürede hangisi daha çok öğrenecek?
''',

r'''
#Batch 512 ile 5 epoch (batch 64 sonucu yukarıdaki lr = 0.01 deneyinden)
egitim_512, dogrulama_512, _ = veri_yukleyicileri(batch=512)
torch.manual_seed(42)
model = cnn_model().to(cihaz)
bas = time.time()
g512 = egit(model, egitim_512, dogrulama_512, epoch_sayisi=EPOCH, lr=0.01)
print(f"\nBatch 512 toplam süre: {time.time() - bas:.0f} sn")

plt.figure(figsize=(7, 4))
plt.plot(epochlar, [d * 100 for d in lr_sonuclari[0.01]["dogrulama_dogruluk"]], "o-", label="batch 64 (704 güncelleme/epoch)")
plt.plot(epochlar, [d * 100 for d in g512["dogrulama_dogruluk"]], "s-", label="batch 512 (88 güncelleme/epoch)")
plt.title("Doğrulama doğruluğu (%), lr = 0.01"); plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("sonuclar/05_batch_boyutu.png", dpi=120); plt.show()
print(f"Batch 64  → 5. epoch doğrulama: %{lr_sonuclari[0.01]['dogrulama_dogruluk'][-1] * 100:.1f}")
print(f"Batch 512 → 5. epoch doğrulama: %{g512['dogrulama_dogruluk'][-1] * 100:.1f}")
''',

r'''#MD## 3. Öğrenme oranını eğitim boyunca değiştirmek

Dağ benzetmesine dönersek: başta vadiden çok uzaktayken **büyük adımlar**, vadiye yaklaştıkça **küçük adımlar**
atmak mantıklı. **Öğrenme oranı zamanlayıcısı** (scheduler) bunu yapar. Yaygın bir yöntem **kosinüs**:
öğrenme oranı yumuşak bir eğriyle başlangıç değerinden sıfıra iner. 6. adımda bunu kullanacağız
(`egit(..., kosinus=True)`).
''',

r'''
#Kosinüs zamanlayıcısının 30 epoch boyunca öğrenme oranı
optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.05)
zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
oranlar = []
for _ in range(30):
    oranlar.append(optimizer.param_groups[0]["lr"])
    optimizer.step(); zamanlayici.step()

plt.figure(figsize=(7, 3.5))
plt.plot(range(1, 31), oranlar, "o-")
plt.title("Kosinüs zamanlayıcısı: epoch başına öğrenme oranı"); plt.xlabel("Epoch"); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("sonuclar/05_kosinus.png", dpi=120); plt.show()

with open("sonuclar/05_gecmis.json", "w", encoding="utf-8") as f:
    json.dump({"lr": {str(k): v for k, v in lr_sonuclari.items()}, "batch512": g512}, f)
''',

r'''#MD## Özet

- **Öğrenme oranı** en kritik ayar: çok büyükse eğitim kararsızlaşır, çok küçükse yavaş kalır.
- **Batch boyutu** büyüdükçe her güncelleme daha sağlam ama epoch başına güncelleme sayısı azalır;
  aynı öğrenme oranı ve epoch sayısıyla büyük batch genelde daha geride kalır.
  (Büyük batch kullanılacaksa öğrenme oranı da genelde büyütülür.)
- **Zamanlayıcı:** büyük adımlarla başla, küçük adımlarla bitir.
- Bütün bu seçimleri **doğrulama setine** bakarak yaptık.
''',
]

if __name__ == "__main__":
    defter_yaz(HUCRELER, "05_egitim_ayarlari.ipynb")

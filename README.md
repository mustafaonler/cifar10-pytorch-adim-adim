# CIFAR-10 Görüntü Sınıflandırma: PyTorch ile Adım Adım

Yapay zekâya yeni başlayan biri olarak CIFAR-10 görüntü sınıflandırma problemini **sistemin mantığını anlayarak**,
adım adım çözdüğüm öğrenme projesi. Amaç en yüksek skoru almak değil, bir görüntü sınıflandırıcının her parçasının
**neden** var olduğunu deneyerek görmekti: her adımda bir sorunu gözlemleyip ona uygun yöntemi ekledim ve etkisini ölçtüm.

Her adım ayrı bir Jupyter notebook; tüm açıklamalar Türkçe ve notebook'lar çıktılarıyla birlikte GitHub'da doğrudan okunabilir.

> **Sonuç:** Hiç görmediği 10.000 test görüntüsünde **%88,0** doğruluk.
> Rastgele tahmin %10 → tam bağlı ağ %52,9 → CNN %74,1 → ezberlemeye karşı önlemli CNN **%88,0**

![Adım adım ilerleme](sonuclar/07_yolculuk.png)

## Proje ne yapıyor?

32×32 piksellik renkli bir görüntüye bakıp **10 sınıftan hangisine ait olduğunu** ve buna ne kadar emin olduğunu tahmin ediyor:
uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon.

**Sınırları:** Sadece bu 10 sınıfı biliyor (başka bir nesne gösterilirse yine bu 10'dan birini seçer);
küçük ve düşük çözünürlüklü görüntülerle eğitildi; bir uygulama arayüzü yok, notebook'lar içinde çalışıyor.

**Veri seti:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60.000 görüntü (50.000 eğitim, 10.000 test), her sınıfta eşit sayıda.
Eğitim setinden 5.000 görüntü **doğrulama** için ayrıldı; tüm kararlar doğrulama setine bakılarak verildi, test seti sadece en sonda bir kez kullanıldı.

## Adımlar ve sonuçlar

| # | Notebook | Konu | Sonuç |
|---|---|---|---|
| 1 | [01_veriyi_tanima](01_veriyi_tanima.ipynb) | Veriyi tanıma: görüntü = sayı tablosu, sınıf dağılımı, kanal istatistikleri | Veri dengeli; rastgele tahmin = %10 |
| 2 | [02_on_isleme](02_on_isleme.ipynb) | `ToTensor`, `Normalize`, doğrulama seti, `DataLoader` | 45k eğitim / 5k doğrulama / 10k test |
| 3 | [03_ilk_model](03_ilk_model.ipynb) | Tam bağlı ağ (MLP), kayıp, geri yayılım, optimizer, eğitim döngüsü | Doğrulama **%52,9**; ezberleme ve "komşuluk körlüğü" görüldü |
| 4 | [04_cnn](04_cnn.ipynb) | Evrişimli sinir ağı (CNN): filtre, pooling, özellik haritaları | Doğrulama **%74,1** (daha az parametreyle); piksel karıştırınca %48,6'ya düştü |
| 5 | [05_egitim_ayarlari](05_egitim_ayarlari.ipynb) | Öğrenme oranı, batch boyutu, kosinüs zamanlayıcısı | lr 0.1 → %33, 0.01 → %73, 0.001 → %51; batch 512 → %55 |
| 6 | [06_ezberleme](06_ezberleme.ipynb) | Veri artırma, dropout, batch normalization | Doğrulama **%88,5**; eğitim–doğrulama farkı 24 puandan 2 puana indi |
| 7 | [07_degerlendirme](07_degerlendirme.ipynb) | Test seti, sınıf bazında başarı, karışıklık matrisi | Test **%88,0**; en çok karışan: kedi ↔ köpek |

## Öne çıkan bulgular

**1. CNN gerçekten görüntünün yapısını kullanıyor.** Tüm görüntülerdeki pikselleri aynı rastgele sırayla karıştırdım.
Tam bağlı ağın sonucu hiç değişmedi (%52,9 → %53,3): pikselleri zaten düz bir liste olarak görüyor.
CNN ise %74,1'den %48,6'ya düştü, çünkü gücü komşu piksellerden geliyor.

![Piksel karıştırma deneyi](sonuclar/04_karistirma_deneyi.png)

**2. Öğrenme oranı en kritik ayar.** Aynı model, aynı 5 epoch: öğrenme oranı 0,1 ile %33'te takıldı, 0,01 ile %73'e çıktı,
0,001 ile %51'de kaldı. Batch boyutunu 64'ten 512'ye çıkarmak epoch başına güncelleme sayısını 704'ten 88'e düşürdü ve sonucu %73'ten %55'e indirdi.

**3. Ezberleme (overfitting) en büyük sorundu.** İlk CNN eğitim setinde %98'e ulaşırken doğrulamada %74'te kaldı.
Veri artırma, dropout ve BatchNorm ekledikten sonra fark 24 puandan 2 puana indi ve doğrulama %88,5'e çıktı;
yeni model üstelik daha az parametreye sahip (815 bin, önceki 1,12 milyon).

![Ezberlemenin azalması](sonuclar/06_karsilastirma.png)

**4. Hatalar rastgele değil.** En çok karışan çift **kedi ↔ köpek** (199 hata), bunu 1. adımda veriye bakarak tahmin etmiştim.
Kedi en zor sınıf (%72), otomobil en kolay (%95). Model nesnenin yanında arka plana da bakıyor (yeşil arka planlı kuşu geyik sanabiliyor)
ve modelin "%100 eminim" deyip yanıldığı bazı test görüntülerinin etiketi de şüpheli: veri setinin kendisinde birkaç hatalı etiket var.

![Karışıklık matrisi](sonuclar/07_karisiklik_matrisi.png)

## Öğrendiklerim

| Adım | Kavram | Kısaca |
|---|---|---|
| 1 | Veriyi tanımak | Görüntü bilgisayar için sayı tablosudur; dengeli veride rastgele tahmin = alt çizgi |
| 2 | Ön işleme | Normalizasyon eğitimi kararlı kılar; eğitim / doğrulama / test ayrımı; veri paketler (batch) halinde verilir |
| 3 | Öğrenme döngüsü | tahmin → kayıp → geri yayılım → güncelleme; bunun binlerce kez tekrarı = öğrenme |
| 4 | CNN | Küçük filtreler komşu piksellerden desen çıkarır; aynı filtre her yerde kullanılır |
| 5 | Hiperparametreler | Öğrenme oranı ve batch boyutu sonucu büyük ölçüde etkiler; doğrulama setiyle seçilir |
| 6 | Genelleme | Veri artırma, dropout ve BatchNorm modelin ezberlemesini engeller |
| 7 | Değerlendirme | Tek bir yüzde yetmez; karışıklık matrisi hataların nerede ve neden olduğunu gösterir |

## Öğrenirken sorduğum sorular

Proje boyunca aklıma takılan soruların kısa cevapları.

<details open>
<summary><b>Başlangıç</b></summary>

**CIFAR-10 nedir, öğretici bir proje mi?**
10 sınıfa ait 60.000 küçük (32×32) renkli görüntüden oluşan bir veri seti; görev, görüntünün hangi sınıfa ait olduğunu tahmin etmek.
Başlangıç için çok uygun: veri küçük ve hızlı eğitiliyor, ne çok kolay (MNIST gibi %99) ne çok zor; normalizasyon, CNN, kayıp,
geri yayılım, overfitting gibi temel kavramların neredeyse hepsini kapsıyor.

**PyTorch nedir, neden kullandık?**
Sinir ağı kurup eğitmek için açık kaynaklı bir Python kütüphanesi (Meta, 2016). Üç şey sağlar: GPU'da çalışan **tensörler**,
gradyanları tek satırda hesaplayan **otomatik türev** (`kayip.backward()`) ve hazır **yapı taşları** (katmanlar, kayıp, optimizer, DataLoader).
Seçme sebeplerimiz: Windows'ta GPU'yu kullanabiliyor (TensorFlow kullanamıyor); eğitim döngüsünü kendimiz yazdığımız için
mantığı açıkça görüyoruz (Keras'ta `model.fit()` bunu gizler); bugün en yaygın kullanılan kütüphane.

</details>

<details open>
<summary><b>1. adım: Veriyi tanıma</b></summary>

**Model en çok hangi sınıfları karıştırır?**
En büyük aday **kedi–köpek** (benzer şekil, 32×32'de ayırt edici detaylar kayboluyor). Ayrıca otomobil–kamyon, geyik–at,
uçak–gemi (ikisinde de mavi arka plan) ve uçak–kuş. Model nesne kadar **arka plana** da bakabilir.
*(7. adımda doğrulandı: en çok karışan çift kedi–köpek.)*

**Rastgele tahmin yapan bir model yüzde kaç alır?**
10 dengeli sınıf olduğu için **%10**. Bu bizim alt çizgimiz: bir model %10 civarındaysa hiçbir şey öğrenmemiştir.

**Ham 0–255 piksel değerlerini doğrudan vermenin sakıncası var mı?**
Evet. Büyük girişler büyük toplamlar üretir; ağırlıktaki küçük değişiklik çıktıyı çok oynatır, eğitim kararsızlaşır ve yavaşlar.
Çözüm **normalizasyon**: önce 0–1 aralığına, sonra her kanal ortalama 0, standart sapma 1 olacak şekilde ölçeklemek.

</details>

<details open>
<summary><b>2. adım: Ön işleme</b></summary>

**`ToTensor` ne yapar?**
Görüntüyü PyTorch'un okuyabileceği hale getirir: (1) her sayıyı 255'e bölüp 0–1 arasına küçültür, (2) sırayı "piksel piksel"
`(32, 32, 3)` yerine "renk renk" `(3, 32, 32)` yapar. Görüntünün kendisi değişmez, sadece yazılış biçimi değişir.

**`ToTensor` bir veri artırma (data augmentation) adımı mı?**
Hayır. `ToTensor` her seferinde aynı sonucu veren, tüm setlere uygulanan zorunlu bir **biçim dönüştürme**dir. Veri artırma ise
görüntünün rastgele değiştirilmiş versiyonlarını (aynalama, kaydırma) üretir, sadece eğitim setine uygulanır ve amacı ezberlemeyi azaltmaktır.
İkisi de kodda `transforms` içinde yan yana yazıldığı için karıştırılabiliyor.

**DataLoader nedir, ne zaman yaptık, ne işe yarar?**
Veriyi modele **paketler halinde** veren PyTorch aracı. 2. adımda kurduk, şimdi `veri.py` içinde duruyor.
`Dataset` bir depo gibidir (`veri[5]` → tek görüntü + etiket); `DataLoader` bu depodan görüntüleri alıp 64'lük paketler yapar.
Üç işi var: **paketleme** (64 görüntü → `(64, 3, 32, 32)`), **karıştırma** (her epoch'ta sıra değişir, model sıraya alışmaz),
**anında dönüştürme** (ToTensor + Normalize'ı görüntü istendiği an uygular, hepsini önceden bellekte tutmaz).
Eğitimde `for x, y in egitim_yukleyici:` döngüsü bir epoch'ta 704 paketi sırayla verir.

**Batch ve batch boyutu nedir, ne işe yarar?**
Batch, modele **aynı anda** verilen görüntü grubudur; batch boyutu bu gruptaki görüntü sayısıdır (bizde 64).
Model 64 görüntüyü birlikte işler, hatalarının **ortalamasına** bakıp ağırlıkları **bir kez** günceller.
Tek tek vermek çok gürültülü ve yavaş, hepsini birden vermek belleğe sığmaz ve epoch başına tek güncelleme demektir; batch ikisinin ortası.
Ayrıca GPU 64 görüntüyü paralel işleyerek hız kazandırır.

</details>

<details open>
<summary><b>3. adım: İlk model</b></summary>

**Epoch nedir, ne işe yarar?**
Eğitim setinin tamamının modelden bir kez geçmesi. Bizde 45.000 görüntü ÷ 64'lük paket = 704 paket = 704 güncelleme = 1 epoch.
Her güncelleme küçük bir adım olduğu için tek tur yetmez (1. epoch %46, 7. epoch %53). Ama çok fazla epoch **ezberlemeye** yol açar:
7. epoch'tan sonra eğitim başarısı artarken doğrulama başarısı durdu. Doğru epoch sayısına doğrulama eğrisine bakarak karar verilir.

</details>

<details open>
<summary><b>4. adım: CNN</b></summary>

**MLP ve CNN nedir, farkları ne, nasıl çalışırlar?**
**MLP (tam bağlı ağ)** görüntüyü 3.072 sayılık düz bir listeye çevirir; her nöron bu sayıların **hepsine** bakar.
Hangi pikselin hangisinin yanında olduğunu bilmez (pikselleri karıştırınca sonucu değişmedi).
**CNN (evrişimli ağ)** görüntüye 3×3'lük küçük **filtrelerle** bakar; filtre görüntü üzerinde kayarak komşu piksellerden
kenar, köşe, doku gibi desenleri bulur. Aynı filtre her yerde kullanıldığı için daha az parametreyle çalışır, nesne nerede olursa olsun tanır.
İlk katmanlar basit desenleri, sonraki katmanlar bunları birleştirip göz, tekerlek gibi parçaları yakalar; en sonda tam bağlı katman karar verir.
Sonuç: MLP %52,9, CNN %74,1 (daha az parametreyle).

</details>

<details open>
<summary><b>5. adım: Eğitim ayarları</b></summary>

**Öğrenme oranı nedir, ne işe yarar?**
Her güncellemede ağırlıkların **ne kadar büyük adımla** değişeceğini belirleyen sayı: `yeni ağırlık = eski − öğrenme oranı × gradyan`.
Gradyan yönü söyler, öğrenme oranı adımın boyunu. Çok büyükse model savrulur ve öğrenemez (0,1 → %33),
çok küçükse çok yavaş öğrenir (0,001 → %51); uygun değer (0,01 → %73) doğrulama setine bakılarak seçilir.

</details>

<details open>
<summary><b>6. adım: Ezberlemeyle mücadele</b></summary>

**Veri artırma nedir, ne işe yarar?**
Eğitim görüntülerini her epoch'ta **rastgele değiştirerek** (kaydırma, aynalama) göstermek. Aynalanmış kedi hâlâ kedidir;
model aynı görüntüyü hiç birebir aynı görmediği için **ezberleyemez**, nesnenin kendisini öğrenmek zorunda kalır. Sadece eğitim setine uygulanır.

**Dropout nedir, ne işe yarar?**
Eğitim sırasında her adımda nöronların bir kısmını (bizde %30) **rastgele kapatmak**. Model tek bir nörona ya da tek bir ipucuna
(ör. "mavi arka plan = gemi") güvenemez, birçok farklı ipucu öğrenir; bu da ezberlemeyi azaltır. Değerlendirmede kapalıdır, tüm nöronlar çalışır.

**BatchNorm nedir, ne işe yarar?**
2. adımdaki normalizasyonun **ağın içindeki** hali: her evrişim katmanının çıktısını, paket içinde ortalama 0, standart sapma 1 olacak şekilde ölçekler.
Katmanlar arasında sayıların aşırı büyüyüp küçülmesini engeller; eğitim daha **kararlı ve hızlı** olur, daha büyük öğrenme oranı kullanılabilir.

</details>

## Nasıl okunur, nasıl çalıştırılır?

**Sadece okumak için:** Notebook'ları sırayla (01 → 07) GitHub'da açmak yeterli; tüm çıktılar ve grafikler içlerinde kayıtlı.

**Çalıştırmak için** (Windows, NVIDIA GPU):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m ipykernel install --user --name cifar10 --display-name "Python (cifar10)"
```

Ardından Jupyter'de **"Python (cifar10)"** çekirdeğini seçip notebook'ları sırayla çalıştırın.

- Veri seti (~170 MB) ilk çalıştırmada `data/` klasörüne otomatik indirilir.
- Eğitilmiş modeller `agirliklar/` klasöründe hazır; 7. adım yeniden eğitim yapmadan çalışır.
- Rastgelelik tohumları sabit, ancak GPU hesaplamaları nedeniyle tekrar çalıştırmada sonuçlar birkaç onda bir puan farklı çıkabilir.
- RTX 4050 Laptop GPU'da bir epoch 8–18 saniye sürdü; tüm notebook'lar toplam ~25 dakikada çalışır.

## Dosya yapısı

```
01_veriyi_tanima.ipynb … 07_degerlendirme.ipynb   → adımlar (çıktılarıyla birlikte)
veri.py          → veri hazırlama: dönüşümler, veri artırma, eğitim/doğrulama/test ayrımı, DataLoader'lar
egitim.py        → eğitim döngüsü, değerlendirme, öğrenme eğrisi çizimi
modeller.py      → MLP, CNN ve gelişmiş CNN tanımları
build_0N.py      → N. adımın notebook'unu üreten betik (nb_araci.py ile)
sonuclar/        → tüm grafikler ve eğitim geçmişleri (.json)
agirliklar/      → eğitilmiş model ağırlıkları (cnn.pt, gelismis_cnn.pt)
```

## Sonraki adımlar

- **Daha derin mimariler** (ör. ResNet): kısayol bağlantıları sayesinde çok daha derin ağlar eğitilebilir; CIFAR-10'da %95 ve üzeri.
- **Transfer öğrenme:** milyonlarca görüntüyle önceden eğitilmiş bir modeli CIFAR-10'a uyarlamak.
- **Kendi fotoğraflarıyla tahmin:** eğitilmiş modeli bir betikle dışarıdan bir görüntü üzerinde kullanmak.

---

Geliştirme ortamı: Python 3.13 · PyTorch 2.14 (CUDA 12.6) · NVIDIA RTX 4050 Laptop GPU · Windows 11

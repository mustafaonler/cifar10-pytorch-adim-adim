# CIFAR-10 Görüntü Sınıflandırma: PyTorch ile Adım Adım

Yapay zekâya yeni başlayan biri olarak CIFAR-10 görüntü sınıflandırma problemini **sistemin mantığını
anlayarak**, adım adım çözdüğüm öğrenme projesi. Her adım ayrı bir Jupyter notebook; tüm açıklamalar Türkçe.

**CIFAR-10:** 10 sınıfa ait (uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon)
60.000 adet 32×32 piksellik renkli görüntü. 50.000 eğitim, 10.000 test.

## Adımlar

| # | Notebook | Konu | Sonuç |
|---|---|---|---|
| 1 | [01_veriyi_tanima](01_veriyi_tanima.ipynb) | Veriyi tanıma: görüntü = sayı tablosu, sınıf dağılımı, kanal istatistikleri | Veri dengeli; rastgele tahmin = %10 |
| 2 | [02_on_isleme](02_on_isleme.ipynb) | `ToTensor`, `Normalize`, doğrulama seti, `DataLoader` | 45k eğitim / 5k doğrulama / 10k test |
| 3 | [03_ilk_model](03_ilk_model.ipynb) | Tam bağlı ağ (MLP), kayıp, geri yayılım, eğitim döngüsü | Doğrulama **%52,9**; ezberleme ve "komşuluk körlüğü" görüldü |
| 4 | — | Evrişimli sinir ağı (CNN) | *sırada* |
| 5 | — | Eğitim döngüsünü derinlemesine: öğrenme oranı, batch boyutu | |
| 6 | — | Ezberlemeyle mücadele: veri artırma, dropout, batch normalization | |
| 7 | — | Değerlendirme: test seti, karışıklık matrisi | |

## Dosya yapısı

```
veri.py          → veri hazırlama (dönüşümler, ayırma, DataLoader'lar)
egitim.py        → eğitim döngüsü ve değerlendirme fonksiyonları
build_0N.py      → N. adımın notebook'unu üreten betik
0N_*.ipynb       → çalıştırılmış notebook'lar (çıktılarıyla birlikte)
sonuclar/        → grafikler ve eğitim geçmişleri
```

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m ipykernel install --user --name cifar10 --display-name "Python (cifar10)"
```

Veri seti (~170 MB) ilk notebook çalıştırıldığında `data/` klasörüne otomatik indirilir.

Geliştirme ortamı: Python 3.13, PyTorch 2.14 (CUDA 12.6), NVIDIA RTX 4050 Laptop GPU.

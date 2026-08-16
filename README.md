# Stock Price Prediction with PyTorch

Microsoft CSU Turkey Yaz Okulu 2026 kapsamında hazırlanan proje. Amaç, geçmiş hisse senedi
kapanış fiyatlarını kullanarak bir LSTM (Long Short-Term Memory) modeli ile gelecek fiyat
tahmini yapmaktır.

## Yöntem

1. **Veri**: `yfinance` kütüphanesi ile Yahoo Finance'ten geçmiş fiyat verisi çekilir.
2. **Ön işleme**: Fiyatlar `MinMaxScaler` ile 0-1 aralığına normalize edilir, ardından
   son 60 günlük pencereler halinde diziler (sequence) oluşturulur.
3. **Model**: PyTorch ile yazılmış 2 katmanlı bir LSTM ağı, ardından tek nöronlu bir
   çıkış katmanı (Linear) kullanılır.
4. **Eğitim**: Adam optimizer ve MSE loss ile 50 epoch boyunca eğitilir.
5. **Değerlendirme**: Test seti üzerinde RMSE hesaplanır ve gerçek/tahmin fiyatlar
   grafikle karşılaştırılır.

## Kurulum ve Çalıştırma

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python stock_predictor.py
```

## Sonuçlar

Çalıştırıldığında `prediction_result.png` dosyası oluşur ve terminalde test RMSE değeri
yazdırılır. (Kendi çalıştırma sonucundaki grafiği ve RMSE değerini buraya ekleyin.)

## Kullanılan Teknolojiler

- Python 3
- PyTorch
- yfinance
- scikit-learn
- matplotlib

## Geliştirme Fikirleri (opsiyonel)

- Birden fazla hisse ile karşılaştırma
- Ek özellikler (volume, teknik indikatörler) ekleme
- Farklı mimariler (GRU, Transformer) ile karşılaştırma

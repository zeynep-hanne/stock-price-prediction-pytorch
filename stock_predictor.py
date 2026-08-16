"""
Stock Price Prediction with PyTorch (LSTM)
Microsoft CSU Turkey Yaz Okulu Projesi

Kullanim:
    python stock_predictor.py

Ayarlar asagidaki "AYARLAR" bolumunden degistirilebilir.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# ============ AYARLAR ============
TICKER = "AAPL"          # Hangi hisseyi tahmin edecegiz
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"
SEQ_LENGTH = 60           # Kac gunluk gecmise bakarak tahmin yapacagiz
TRAIN_SPLIT = 0.8
HIDDEN_SIZE = 64
NUM_LAYERS = 2
EPOCHS = 50
LEARNING_RATE = 0.001
BATCH_SIZE = 32
# ==================================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Kullanilan cihaz: {device}")


def download_data():
    print(f"{TICKER} verisi indiriliyor...")
    df = yf.download(TICKER, start=START_DATE, end=END_DATE)
    df.to_csv(f"{TICKER}_data.csv")
    print(f"Veri indirildi: {len(df)} satir")
    return df[["Close"]].values


def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i + seq_length])
        ys.append(data[i + seq_length])
    return np.array(xs), np.array(ys)


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # son zaman adimini al
        return self.fc(out)


def main():
    # 1. Veri
    raw_prices = download_data()

    # 2. Normalizasyon
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(raw_prices)

    # 3. Sequence olustur
    X, y = create_sequences(scaled_prices, SEQ_LENGTH)

    # 4. Train/test split
    split_idx = int(len(X) * TRAIN_SPLIT)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

    print(f"Egitim ornegi: {len(X_train)}, Test ornegi: {len(X_test)}")

    # 5. Model
    model = LSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 6. Egitim dongusu
    print("\nEgitim basliyor...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(X_train_t.size(0))
        epoch_loss = 0.0

        for i in range(0, X_train_t.size(0), BATCH_SIZE):
            idx = permutation[i:i + BATCH_SIZE]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{EPOCHS} - Loss: {epoch_loss:.6f}")

    # 7. Degerlendirme
    model.eval()
    with torch.no_grad():
        predictions = model(X_test_t).cpu().numpy()

    predictions_actual = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_actual, predictions_actual))
    print(f"\nTest RMSE: {rmse:.2f} USD")

    # 8. Gorsellestirme
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_actual, label="Gercek Fiyat", color="blue")
    plt.plot(predictions_actual, label="Tahmin Edilen Fiyat", color="red")
    plt.title(f"{TICKER} Hisse Fiyati Tahmini (LSTM) - RMSE: {rmse:.2f}")
    plt.xlabel("Zaman (Test Gunleri)")
    plt.ylabel("Fiyat (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=150)
    print("Grafik kaydedildi: prediction_result.png")
    plt.show()

    # 9. Modeli kaydet
    torch.save(model.state_dict(), "lstm_model.pth")
    print("Model kaydedildi: lstm_model.pth")


if __name__ == "__main__":
    main()

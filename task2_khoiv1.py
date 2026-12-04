import os
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_HOME"] = str(ROOT / ".cache/keras")
warnings.filterwarnings("ignore", message="RNN module weights are not part.*")

import numpy as np
import pandas as pd
import keras
from keras import Model
from keras.layers import Input, LSTM, RepeatVector, Attention, Concatenate, Dense
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

keras.utils.set_random_seed(42)
n_steps, n_pred = 24, 5
units, epochs, batch_size = 64, 20, 128
pred_column = "Production"

# 1. Đọc CSV, chuyển sang UTC; bỏ cửa sổ qua giờ DST chưa xác định.
# Europe/Paris là giả định múi giờ, cần xác nhận với nguồn dữ liệu.
df = pd.read_csv(ROOT / "Energy Production Dataset.csv")
timestamp = pd.DatetimeIndex(
    pd.to_datetime(df["Date"], format="%m/%d/%Y")
    + pd.to_timedelta(df["Start_Hour"], unit="h")
).tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="raise")

data = df.loc[timestamp.notna(), [pred_column]].copy()
data.index = timestamp.dropna().tz_convert("UTC")
assert data.index.is_unique, "Unexpected duplicate timestamps"
data = data.sort_index().asfreq("h")

# 2. Đặc trưng chu kỳ ngày/năm theo giờ địa phương.
calendar = data.index.tz_convert("Europe/Paris")
hour = calendar.hour.to_numpy() / 24
year = (calendar.dayofyear.to_numpy() - 1 + hour) / np.where(calendar.is_leap_year, 366, 365)
data["hour_sin"] = np.sin(2 * np.pi * hour)
data["hour_cos"] = np.cos(2 * np.pi * hour)
data["doy_sin"] = np.sin(2 * np.pi * year)
data["doy_cos"] = np.cos(2 * np.pi * year)

# 3. Chia 70/15/15 theo thời gian; scaler chỉ fit trên train.
train_end, val_end = int(len(data) * 0.70), int(len(data) * 0.85)
scaler = MinMaxScaler().fit(data.iloc[:train_end][[pred_column]].dropna())
data[pred_column] = scaler.transform(data[[pred_column]]).ravel()
values = data.to_numpy(dtype=np.float32)


def split_sequences(start, stop):
    X, y = [], []
    for t in range(max(start, n_steps), stop - n_pred + 1):
        seq_x = values[t - n_steps:t]
        seq_y = values[t:t + n_pred, 0]
        if np.isfinite(seq_x).all() and np.isfinite(seq_y).all():
            X.append(seq_x)
            y.append(seq_y)
    return np.asarray(X), np.asarray(y)[..., None]


X_train, y_train = split_sequences(0, train_end)
X_val, y_val = split_sequences(train_end, val_end)
X_test, y_test = split_sequences(val_end, len(data))

# 4. Encoder → lặp context 5 lần → Decoder → cross-attention → 5 giá trị.
inputs = Input(shape=X_train.shape[1:])
encoder, h, c = LSTM(units, return_sequences=True, return_state=True)(inputs)
decoder = LSTM(units, return_sequences=True)(
    RepeatVector(n_pred)(h), initial_state=[h, c]
)
context = Attention()([decoder, encoder])
outputs = Dense(1)(Concatenate()([decoder, context]))
model = Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
    loss="mse", metrics=["mae"],
)

# 5. Hiển thị tiến trình train; early stopping dùng validation riêng.
history = model.fit(
    X_train, y_train, epochs=epochs, batch_size=batch_size,
    validation_data=(X_val, y_val), shuffle=False, verbose=1,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
)

# 6. Dự báo và đổi về đơn vị gốc trước khi tính metric.
y_pred = model.predict(X_test, batch_size=batch_size, verbose=0)
y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, n_pred)
y_pred = scaler.inverse_transform(y_pred.reshape(-1, 1)).reshape(-1, n_pred)


def metrics(actual, predicted):
    actual, predicted = actual.astype(np.float64).ravel(), predicted.astype(np.float64).ravel()
    error = actual - predicted
    sst = np.sum((actual - actual.mean()) ** 2)
    r2 = 1 - np.sum(error ** 2) / sst if sst > 0 else np.nan
    # R² và NSE trùng công thức khi dùng cùng dữ liệu và cách tổng hợp.
    return {"R2": r2, "NSE": r2, "MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2))}


results = {}
for h in range(n_pred):
    results[f"h{h + 1}"] = metrics(y_true[:, h], y_pred[:, h])
results["Overall"] = metrics(y_true, y_pred)
print("\nTEST METRICS (original units)")
print(pd.DataFrame(results).T.to_string(float_format=lambda x: f"{x:.4f}"))

"""  # /// XÓA DÒNG NÀY ĐỂ BẬT LƯU KẾT QUẢ
import joblib
import matplotlib.pyplot as plt

out = ROOT / "outputs/task2_khoiv1"
out.mkdir(parents=True, exist_ok=True)
model.save(out / "model.keras")
joblib.dump(scaler, out / "scaler.joblib")
pd.DataFrame(results).T.to_csv(out / "metrics.csv")
predictions = pd.DataFrame(y_true, columns=[f"actual_h{h+1}" for h in range(n_pred)])
predictions[[f"predicted_h{h+1}" for h in range(n_pred)]] = y_pred
predictions.to_csv(out / "predictions.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs_run = range(1, len(history.history["loss"]) + 1)
axes[0].plot(epochs_run, history.history["loss"], label="Train")
axes[0].plot(epochs_run, history.history["val_loss"], label="Validation")
axes[0].set(xlabel="Epoch", ylabel="MSE (scaled)")
axes[1].plot(range(1, n_pred + 1), y_true[0], "o-", label="Actual")
axes[1].plot(range(1, n_pred + 1), y_pred[0], "o-", label="Predicted")
axes[1].set(xlabel="Forecast step", ylabel="Production (original units)")
for ax in axes:
    ax.legend()
fig.tight_layout()
fig.savefig(out / "results.png", dpi=150)
plt.close(fig)
print("Saved results to:", out)
"""  # /// XÓA DÒNG NÀY ĐỂ BẬT LƯU KẾT QUẢ

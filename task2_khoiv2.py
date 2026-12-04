"""Task 2 v2: stacked LSTM Encoder, LSTM Decoder, Attention; dự báo 5 giờ."""
import os
import sys
import json
import shutil
import warnings
from pathlib import Path
from datetime import datetime, timezone, timedelta
from contextlib import redirect_stdout, redirect_stderr

ROOT = Path(__file__).resolve().parent
os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_HOME"] = str(ROOT / ".cache/keras")
warnings.filterwarnings("ignore", message="RNN module weights are not part.*")

import numpy as np
import pandas as pd
import keras
import joblib
import torch
from keras import Model
from keras.layers import Input, LSTM, Dropout, RepeatVector, Attention, Concatenate, Dense, Add
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger, TerminateOnNaN
from preprocesstask2_khoi import prepare, inverse_target, sequence_metrics, baseline_predictions

n_steps, n_pred = 24, 5
units, epochs, batch_size = 64, 40, 128


def build_model(zero_scaled):
    # 1. Hai LSTM Encoder đọc 24 giờ đã quan sát; Dropout nhẹ giữa hai lớp.
    history = Input((n_steps, 5), name="history")
    future_calendar = Input((n_pred, 4), name="future_calendar")
    x = LSTM(units, return_sequences=True)(history)
    x = Dropout(0.1)(x)
    encoder, h, c = LSTM(units, return_sequences=True, return_state=True)(x)

    # 2. Lịch tương lai biết trước; không đưa Production tương lai vào decoder.
    decoder_input = Concatenate()([RepeatVector(n_pred)(h), future_calendar])
    decoder = LSTM(units, return_sequences=True)(decoder_input, initial_state=[h, c])
    context = Attention(use_scale=True)([decoder, encoder])
    x = Dense(32, activation="relu")(Concatenate()([decoder, context]))
    change = Dense(1, kernel_initializer="zeros", name="predicted_change")(x)

    # 3. Dự báo = giá trị gần nhất + phần thay đổi model học được.
    last_value = RepeatVector(n_pred)(history[:, -1, :1])
    forecast = Add(name="forecast")([last_value, change])
    outputs = keras.ops.maximum(forecast, zero_scaled)  # Chặn dưới ở 0 theo đơn vị gốc.
    model = Model([history, future_calendar], outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.001, clipnorm=1.0), loss="mse", metrics=["mae"])
    return model


def report(actual, predicted):
    table = sequence_metrics(actual, predicted).drop(index="macro_horizons")
    return table.rename(index={"pooled_pairs": "Overall"})[["R2", "NSE", "MAE", "RMSE"]]


def main(out):
    keras.utils.set_random_seed(42)
    # 4. Dùng lại preprocessing đã kiểm tra: UTC, split thời gian, scaler fit train.
    p = prepare(lookback=n_steps, horizon=n_pred)
    train, val, test = [p.windows[name] for name in ("train", "validation", "test")]
    raw = pd.read_csv(ROOT / "Energy Production Dataset.csv")
    dates = pd.to_datetime(raw["Date"], format="%m/%d/%Y")
    day_counts = raw.groupby(dates).size().rename("hours")
    day_counts.loc[day_counts.ne(24)].to_csv(out / "DST_days.csv", index_label="local_date")
    p.ambiguous_rows.to_csv(out / "ambiguous_DST_rows.csv", index=False)
    print("Data:", len(raw), "rows | Missing cells:", int(raw.isna().sum().sum()), flush=True)
    print("DST days:", day_counts.value_counts().sort_index().to_dict(), flush=True)
    print("12 repeated-hour rows have unknown order; no averaging or interpolation.", flush=True)
    print("Train / validation / test windows:", len(train["X"]), len(val["X"]), len(test["X"]), flush=True)
    print("GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)

    actual = inverse_target(test["y"], p.target_scaler)
    old_file = ROOT / "outputs/task2_khoiv1/test_predictions.csv"
    old = pd.read_csv(old_file) if old_file.exists() else None
    if old is not None:
        # Chỉ đối chiếu timestamp/nhãn để bảo đảm cùng tập test; chưa chấm v2.
        old_times = pd.to_datetime(old["forecast_start_UTC"], utc=True).dt.tz_convert(None).to_numpy()
        np.testing.assert_array_equal(old_times, test["forecast_start"])
        np.testing.assert_allclose(old[[f"actual_h{i}" for i in range(1, 6)]], actual[..., 0], atol=0.003, rtol=0)
    config = {**p.metadata, "seed": 42, "units": units, "max_epochs": epochs,
              "batch_size": batch_size, "shuffle_train_windows": True,
              "architecture": "2 LSTM encoders + dropout + LSTM decoder + attention + residual forecast",
              "optimizer": "Adam", "learning_rate": 0.001, "nonnegative_forecast": True,
              "keras": keras.__version__,
              "torch": torch.__version__, "early_stopping_patience": 8, "lr_patience": 3}
    (out / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for filename in ["task2_khoiv2.py", "preprocesstask2_khoi.py"]:
        shutil.copy2(ROOT / filename, out / filename)
    joblib.dump(p.target_scaler, out / "target_scaler.joblib")

    # 5. Dùng đủ mọi cửa sổ train; chỉ validation quyết định checkpoint và dừng sớm.
    model = build_model(float(p.target_scaler.min_[0]))  # Giá trị 0 sau MinMax scaling.
    print(f"Parameters: {model.count_params():,} | Max epochs: {epochs} | Steps/epoch: {(len(train['X']) + batch_size - 1) // batch_size}", flush=True)
    history = model.fit(
        [train["X"], train["future_calendar"]], train["y"],
        validation_data=([val["X"], val["future_calendar"]], val["y"]),
        epochs=epochs, batch_size=batch_size, shuffle=True, verbose=2,
        callbacks=[ModelCheckpoint(out / "best_model.keras", monitor="val_loss", save_best_only=True),
                   ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-5, min_delta=1e-5, verbose=1),
                   EarlyStopping(patience=8, min_delta=1e-5, restore_best_weights=True, verbose=1),
                   TerminateOnNaN(), CSVLogger(out / "training_log.csv")])
    assert all(np.isfinite(history.history[key]).all() for key in ("loss", "val_loss"))
    model = keras.models.load_model(out / "best_model.keras", compile=False)

    # 6. Tính metric theo đơn vị gốc, từng horizon và gộp toàn bộ cặp dự báo.
    comparisons = {}
    for name, windows in [("validation", val), ("test", test)]:
        prediction = model.predict([windows["X"], windows["future_calendar"]], batch_size=batch_size, verbose=0)
        truth, prediction = [inverse_target(a, p.target_scaler) for a in (windows["y"], prediction)]
        prediction = np.maximum(prediction, 0)  # Tránh sai số làm tròn rất nhỏ sau inverse.
        metrics = report(truth, prediction)
        metrics.to_csv(out / f"{name}_metrics.csv", index_label="horizon")
        print(f"\n{name.upper()} METRICS (original units)\n{metrics.to_string(float_format=lambda x: f'{x:.4f}')}", flush=True)
        predictions = pd.DataFrame({"forecast_start_UTC": windows["forecast_start"]})
        for h in range(n_pred):
            predictions[f"timestamp_h{h+1}_UTC"] = windows["target_timestamps"][:, h]
            predictions[f"actual_h{h+1}"] = truth[:, h, 0]
            predictions[f"predicted_h{h+1}"] = prediction[:, h, 0]
        predictions.to_csv(out / f"{name}_predictions.csv", index=False)
        comparisons[name] = {"V2": metrics.loc["Overall"]}
        for baseline, values in baseline_predictions(windows["X"]).items():
            comparisons[name][baseline] = report(truth, inverse_target(values, p.target_scaler)).loc["Overall"]
        if name == "test" and old is not None:
            comparisons[name]["V1_saved"] = report(truth, old[[f"predicted_h{i}" for i in range(1, 6)]].to_numpy()).loc["Overall"]
        comparison = pd.DataFrame(comparisons[name]).T
        comparison.to_csv(out / f"{name}_comparison.csv", index_label="model")
        print(f"\n{name.upper()} COMPARISON\n{comparison.to_string(float_format=lambda x: f'{x:.4f}')}", flush=True)

    # 7. Lưu đường học và dự báo đầu tiên để xem lại.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = pd.read_csv(out / "training_log.csv")
    log.to_csv(out / "training_log.csv", index=False)
    best_epoch = int(log["val_loss"].idxmin()) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(log["epoch"] + 1, log["loss"], label="Train")
    axes[0].plot(log["epoch"] + 1, log["val_loss"], label="Validation")
    axes[0].axvline(best_epoch, linestyle="--", color="gray", label="Best epoch")
    axes[0].set(xlabel="Epoch", ylabel="MSE (scaled)")
    axes[1].plot(range(1, 6), truth[0, :, 0], "o-", label="Actual")
    axes[1].plot(range(1, 6), prediction[0, :, 0], "o-", label="V2")
    axes[1].set(xlabel="Forecast step", ylabel="Production (original units)")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=150)
    plt.close(fig)
    result = {"status": "completed", "epochs_trained": len(log), "best_epoch": best_epoch,
              "best_val_loss": float(log["val_loss"].min()),
              "test_comparison": pd.DataFrame(comparisons["test"]).T.to_dict(orient="index")}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nCompleted {len(log)} epochs; best epoch: {best_epoch}\nSaved: {out}", flush=True)


# Ghi tiến trình ra cả terminal và file; không ảnh hưởng logic model.
class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "outputs/task2_khoiv2" / stamp
    out.mkdir(parents=True)
    with (out / "console.log").open("w", encoding="utf-8") as logfile:
        with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
            print("Output:", out, flush=True)
            main(out)

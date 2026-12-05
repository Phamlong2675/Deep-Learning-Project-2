import numpy as np
from pandas import read_csv
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, RepeatVector, TimeDistributed, Attention, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import set_random_seed
set_random_seed(42)

# 1. Load the 3 scaled splits
features = ['Production', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
train = read_csv('Data/train.csv')
val = read_csv('Data/validation.csv')
test = read_csv('Data/test.csv')

# 2. Create sequences: 24 past hours -> next 5 hours
def split_sequences(data, n_steps, n_pred, pred_col):
    X, y = [], []
    for i in range(len(data) - n_steps - n_pred + 1):
        X.append(data.values[i:i+n_steps, :])
        y.append(data[pred_col].values[i+n_steps:i+n_steps+n_pred])
    return np.asarray(X), np.asarray(y)

n_steps = 24
n_pred = 5
pred_col = 'Production'

X_train, y_train = split_sequences(train[features], n_steps, n_pred, pred_col)
X_val, y_val = split_sequences(val[features], n_steps, n_pred, pred_col)
X_test, y_test = split_sequences(test[features], n_steps, n_pred, pred_col)

y_train = y_train.reshape(y_train.shape[0], n_pred, 1)
y_val = y_val.reshape(y_val.shape[0], n_pred, 1)
y_test = y_test.reshape(y_test.shape[0], n_pred, 1)

# 3. Encoder - Decoder with Attention
inputs = Input(shape=(n_steps, X_train.shape[2]))

# Encoder
encoder_output, state_h, state_c = LSTM(200, return_sequences=True, return_state=True)(inputs)

# Repeat context vector
x = RepeatVector(n_pred)(state_h)

# Decoder
decoder_output = LSTM(200, return_sequences=True)(x)

# Attention: Query = decoder output, Value = encoder output
attention_output = Attention()([decoder_output, encoder_output])

# Combine decoder output and attention output
x = Concatenate()([decoder_output, attention_output])

# Dense layer to combine the features before the output
x = TimeDistributed(Dense(64, activation='relu'))(x)

# Output: one value for each of the 5 future hours
outputs = TimeDistributed(Dense(1))(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# Stop when validation loss stops improving and keep the best weights
callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4)]

model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=callbacks)

# 4. Convert values back to MWh using the train min/max
p_min = train['Production_MWh'].min()
p_max = train['Production_MWh'].max()

def to_mwh(y):
    return y.reshape(-1, n_pred) * (p_max - p_min) + p_min

# 5. Evaluate on the test set: R2, NSE, MAE, RMSE for each step and for all 5 steps
def evaluate(y_true, y_pred):
    r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2
    nse = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return r2, nse, mae, rmse


y_pred = to_mwh(model.predict(X_test, verbose=0))
y_true = to_mwh(y_test)

for h in range(n_pred):
    r2, nse, mae, rmse = evaluate(y_true[:, h], y_pred[:, h])
    print('t+%d -> R2: %.4f, NSE: %.4f, MAE: %.2f, RMSE: %.2f' % (h + 1, r2, nse, mae, rmse))

r2, nse, mae, rmse = evaluate(y_true.reshape(-1), y_pred.reshape(-1))
print('All -> R2: %.4f, NSE: %.4f, MAE: %.2f, RMSE: %.2f' % (r2, nse, mae, rmse))
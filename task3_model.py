import json
import numpy as np
from pandas import read_csv
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Rescaling, RandomRotation, RandomTranslation, RandomContrast, Conv2D,
                                     BatchNormalization, Activation, MaxPooling2D, Dropout, Permute, Reshape,
                                     Dense, LSTM, Bidirectional, RepeatVector, TimeDistributed, Attention,
                                     Concatenate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import set_random_seed
set_random_seed(42)

# 1. Load the processed manifest and the character vocabulary
DATA_DIR = 'outputs/task3'
data = read_csv(DATA_DIR + '/processed_manifest.csv')

with open(DATA_DIR + '/character_vocabulary.json', encoding='utf-8') as f:
    vocab = json.load(f)
char_to_id = vocab['char_to_id']
id_to_char = {int(k): v for k, v in vocab['id_to_char'].items()}
num_classes = vocab['num_classes']

# 2. Load colour images and encode labels as character IDs
def load_split(split):
    part = data[data['split'] == split]
    X = np.asarray([np.asarray(Image.open(p).convert('RGB')) for p in part['crop_path']])
    y = np.asarray([[char_to_id[c] for c in text] for text in part['text']])
    return X, y

X_train, y_train = load_split('train')
X_val, y_val = load_split('val')
X_test, y_test = load_split('test')

# 3. CNN + BiLSTM Encoder, LSTM Decoder with Attention
def conv_block(x, filters, pool):
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return MaxPooling2D(pool)(x)

inputs = Input(shape=X_train.shape[1:])
x = Rescaling(1.0 / 255)(inputs)

# Light data augmentation (training only)
x = RandomTranslation(0.05, 0.02, fill_mode='nearest')(x)
x = RandomRotation(0.01, fill_mode='nearest')(x)
x = RandomContrast(0.2)(x)

# CNN: 64x512 image -> 4x64 feature map
x = conv_block(x, 64, (2, 2))
x = conv_block(x, 128, (2, 2))
x = conv_block(x, 256, (2, 2))
x = conv_block(x, 256, (2, 1))
x = Dropout(0.25)(x)

# Feature map -> sequence of 64 columns
x = Permute((2, 1, 3))(x)
x = Reshape((x.shape[1], x.shape[2] * x.shape[3]))(x)
x = Dense(256, activation='relu')(x)

# Encoder: BiLSTM reads the columns in both directions
encoder_output, fh, fc, bh, bc = Bidirectional(LSTM(128, return_sequences=True, return_state=True))(x)
state_h = Concatenate()([fh, bh])

# Repeat context vector
x = RepeatVector(11)(state_h)

# Decoder
decoder_output = LSTM(256, return_sequences=True)(x)

# Attention: Query = decoder output, Value = encoder output
attention_output = Attention()([decoder_output, encoder_output])

# Combine decoder output and attention output
x = Concatenate()([decoder_output, attention_output])
x = Dropout(0.25)(x)

# Output: one character for each of the 11 positions
outputs = TimeDistributed(Dense(num_classes, activation='softmax'))(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 4. Decode with the ISO 6346 container code rules:
#    3 letters + U/J/Z, 6 digits, 1 check digit computed from the first 10 characters
def decode(ids):
    return ''.join(id_to_char[int(i)] for i in ids)

letter_values = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', [10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24,
                                                         25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38]))

def check_digit(code):
    values = [int(c) if c.isdigit() else letter_values[c] for c in code[:10]]
    return sum(v * 2 ** i for i, v in enumerate(values)) % 11 % 10

def is_valid(code):
    return code[10].isdigit() and check_digit(code) == int(code[10])

# Allowed characters at each position
mask = np.zeros((11, num_classes))
mask[:3, [i for c, i in char_to_id.items() if c.isalpha()]] = 1
mask[3, [char_to_id[c] for c in 'UJZ']] = 1
mask[4:, [char_to_id[c] for c in '0123456789']] = 1

def decode_iso(probs):
    probs = probs * mask
    ids = probs.argmax(axis=1)
    if is_valid(decode(ids)):
        return ids
    # Try replacing one character by its 2nd or 3rd choice, keep the most likely valid code
    best, best_score = ids, 0
    for pos in range(11):
        for c in np.argsort(probs[pos])[-3:-1]:
            candidate = ids.copy()
            candidate[pos] = c
            score = np.prod(probs[np.arange(11), candidate])
            if score > best_score and is_valid(decode(candidate)):
                best, best_score = candidate, score
    return best

def predict(X):
    probs = model.predict(X, verbose=0)
    return np.asarray([decode_iso(p) for p in probs])

# 5. Train
callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6)]

model.fit(
    X_train, y_train,
    epochs=80,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=2)

# 6. Evaluate on the test set
#    CER = share of wrong characters, Exact_Match = share of codes with all 11 characters right,
#    MAE / RMSE / R2 / NSE are computed on the character IDs
y_pred = predict(X_test)
correct = y_pred == y_test
r2 = r2_score(y_test.ravel(), y_pred.ravel())

print('CER        : %.4f' % (1 - correct.mean()))
print('Exact_Match: %.4f' % correct.all(axis=1).mean())
print('MAE        : %.4f' % mean_absolute_error(y_test.ravel(), y_pred.ravel()))
print('RMSE       : %.4f' % np.sqrt(mean_squared_error(y_test.ravel(), y_pred.ravel())))
print('R2         : %.4f' % r2)
print('NSE        : %.4f' % r2)
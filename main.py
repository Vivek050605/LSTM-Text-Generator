import tensorflow as tf
import numpy as np
import os

# =========================
# 1. Load text file
# =========================
with open("sample.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

print("Text length:", len(text))

# =========================
# 2. Character-level tokenization
# =========================
chars = sorted(list(set(text)))
vocab_size = len(chars)

print("Total characters:", vocab_size)

char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

encoded_text = np.array([char_to_idx[c] for c in text])

# =========================
# 3. Create sequences
# =========================
seq_length = 100
step = 1

sequences = []
next_chars = []

for i in range(0, len(encoded_text) - seq_length, step):
    sequences.append(encoded_text[i:i + seq_length])
    next_chars.append(encoded_text[i + seq_length])

X = np.array(sequences)
y = np.array(next_chars)

print("Total sequences:", X.shape[0])

# =========================
# 4. Build LSTM model
# =========================
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, 128),
    tf.keras.layers.LSTM(256, return_sequences=True),
    tf.keras.layers.LSTM(256),
    tf.keras.layers.Dense(vocab_size, activation="softmax")
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam"
)

model.summary()

# =========================
# 5. Train model
# =========================
history = model.fit(
    X,
    y,
    batch_size=64,
    epochs=15,
    validation_split=0.1
)

# =========================
# 6. Save model
# =========================
model.save("text_generator_lstm.keras")
print("Model saved!")

# =========================
# 7. Text generation function
# =========================
def generate_text(start_text, length=300):
    input_text = start_text.lower()
    generated = input_text

    for _ in range(length):
        encoded = [char_to_idx.get(c, 0) for c in input_text]
        encoded = tf.keras.preprocessing.sequence.pad_sequences(
            [encoded], maxlen=seq_length
        )

        preds = model.predict(encoded, verbose=0)[0]
        next_index = np.random.choice(len(preds), p=preds)
        next_char = idx_to_char[next_index]

        generated += next_char
        input_text = generated[-seq_length:]

    return generated

# =========================
# 8. Test generation
# =========================
print("\nGenerated text:\n")
print(generate_text("artificial intelligence", 50))

"""
CIFAR-10 — Avaliação em 20 imagens
Treina a CNN proposta em sala e registra a efetividade das previsões.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10

# ─────────────────────────────────────────────
# 1. Carregar e pré-processar os dados
# ─────────────────────────────────────────────
(train_images, train_labels), (test_images, test_labels) = cifar10.load_data()

train_images = train_images / 255.0
test_images  = test_images  / 255.0

CLASS_NAMES = [
    'avião', 'automóvel', 'pássaro', 'gato', 'cervo',
    'cachorro', 'sapo', 'cavalo', 'navio', 'caminhão'
]

# ─────────────────────────────────────────────
# 2. Definir o modelo CNN (igual ao proposto em sala)
# ─────────────────────────────────────────────
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32,  (3, 3), activation='relu', input_shape=(32, 32, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64,  (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(10,  activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────
# 3. Treinar o modelo
# ─────────────────────────────────────────────
print("\n=== TREINAMENTO ===")
history = model.fit(
    train_images, train_labels,
    epochs=10,
    validation_data=(test_images, test_labels),
    verbose=1
)

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\nAcurácia geral no conjunto de teste: {test_acc * 100:.2f}%")

model.save('modelo_cifar10.h5')
print("Modelo salvo em 'modelo_cifar10.h5'")

# ─────────────────────────────────────────────
# 4. Selecionar 20 imagens (2 por classe) e avaliar
# ─────────────────────────────────────────────
print("\n=== AVALIAÇÃO EM 20 IMAGENS (2 por classe) ===")

# Seleciona as 2 primeiras ocorrências de cada classe no conjunto de teste
selected_indices = []
for cls in range(10):
    indices = np.where(test_labels.flatten() == cls)[0][:2]
    selected_indices.extend(indices.tolist())

sample_images = test_images[selected_indices]
sample_labels = test_labels[selected_indices].flatten()

# Previsões
predictions   = model.predict(sample_images, verbose=0)
predicted_ids = np.argmax(predictions, axis=1)

# ─────────────────────────────────────────────
# 5. Tabela de resultados
# ─────────────────────────────────────────────
print(f"\n{'#':<4} {'Classe Real':<14} {'Previsto':<14} {'Confiança':>10}  {'Resultado'}")
print("─" * 60)

acertos = 0
resultados = []

for i, (real_id, pred_id, probs) in enumerate(
        zip(sample_labels, predicted_ids, predictions), start=1):

    real_nome  = CLASS_NAMES[real_id]
    pred_nome  = CLASS_NAMES[pred_id]
    confianca  = probs[pred_id] * 100
    correto    = (real_id == pred_id)
    status     = "✓ CORRETO" if correto else "✗ ERRADO"
    if correto:
        acertos += 1

    print(f"{i:<4} {real_nome:<14} {pred_nome:<14} {confianca:>9.1f}%  {status}")
    resultados.append({
        "imagem": i,
        "real": real_nome,
        "previsto": pred_nome,
        "confiança_%": round(float(confianca), 1),
        "correto": correto
    })

# ─────────────────────────────────────────────
# 6. Resumo de efetividade
# ─────────────────────────────────────────────
efetividade = acertos / 20 * 100
print("─" * 60)
print(f"\nACERTOS  : {acertos}/20")
print(f"ERROS    : {20 - acertos}/20")
print(f"EFETIVIDADE: {efetividade:.1f}%")

# Efetividade por classe
print("\n--- Efetividade por classe (2 imagens cada) ---")
for cls in range(10):
    cls_resultados = [r for r in resultados if r["real"] == CLASS_NAMES[cls]]
    cls_acertos    = sum(1 for r in cls_resultados if r["correto"])
    print(f"  {CLASS_NAMES[cls]:<12}: {cls_acertos}/2")

# ─────────────────────────────────────────────
# 7. Exportar relatório em CSV
# ─────────────────────────────────────────────
import csv, os

csv_path = "resultado_20_imagens.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=resultados[0].keys())
    writer.writeheader()
    writer.writerows(resultados)
    writer.writerow({})  # linha em branco
    writer.writerow({"imagem": "TOTAL ACERTOS", "real": acertos,
                     "previsto": "de 20", "confiança_%": efetividade,
                     "correto": ""})

print(f"\nRelatório salvo em '{csv_path}'")

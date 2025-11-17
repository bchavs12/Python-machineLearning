import joblib
import numpy as np

modelo = joblib.load("modelo_emocoes.pkl")
classes = modelo.named_steps["clf"].classes_

print(classes)

while True:
    texto = input("Digite uma frase (ou 'sair'): ")
    if texto.lower() == "sair":
        break

    probs = modelo.predict_proba([texto])[0]
    idx = np.argmax(probs)

    print(f"Predição: {classes[idx]} (confiança {probs[idx]:.2f})")

    # Mostrar probabilidades por classe
    for c, p in zip(classes, probs):
        print(f"{c}: {p:.2f}")
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd
import joblib

# 1. Carregar dataset
dados = pd.read_csv("dataset_emocoes.csv")
TfidfVectorizer(max_features=10000, ngram_range=(1,2), lowercase=True)

# 2. Entradas e rótulos
X = dados["texto"]
y = dados["emocao"]

# 3. Dividir em treino/teste
print(dados["emocao"].value_counts())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# 4. Pipeline (TF-IDF + Logistic Regression multinomial)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000))
])

# 5. Treinar
pipeline.fit(X_train, y_train)

# 6. Avaliar
acc = pipeline.score(X_test, y_test)
print(f"Acurácia: {acc:.3f}")

# 7. Salvar modelo
joblib.dump(pipeline, "modelo_emocoes.pkl")
print("Modelo salvo como modelo_emocoes.pkl")
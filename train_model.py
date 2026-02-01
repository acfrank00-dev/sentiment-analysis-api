import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Crear un dataset de ejemplo (o cargar uno real)
data = {
    'text': [
        'I love this product, it is amazing',
        'This is the best experience ever',
        'I am very happy with the service',
        'Absolutely fantastic!',
        'I hate this, it is terrible',
        'Worst purchase I have ever made',
        'I am disappointed and angry',
        'Not worth the money',
        'It was okay, not great but not bad',
        'Average quality, nothing special'
    ],
    'sentiment': [
        'positive', 'positive', 'positive', 'positive',
        'negative', 'negative', 'negative', 'negative',
        'neutral', 'neutral'
    ]
}

df = pd.DataFrame(data)

# 2. Preprocesamiento y División de datos
X = df['text']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Crear el Pipeline (Vectorización + Modelo)
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('clf', MultinomialNB())
])

# 4. Entrenar el modelo
print("Entrenando el modelo...")
pipeline.fit(X_train, y_train)

# 5. Evaluar el modelo
y_pred = pipeline.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, zero_division=0))

# 6. Guardar el modelo
model_filename = 'sentiment_model.pkl'
joblib.dump(pipeline, model_filename)
print(f"Modelo guardado en {model_filename}")

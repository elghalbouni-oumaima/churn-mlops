# On part d'une image Python légère
FROM python:3.12-slim

# Répertoire de travail
WORKDIR /app

# On installe uniquement le nécessaire pour l'API
RUN pip install --no-cache-dir fastapi uvicorn scikit-learn pandas pydantic joblib dill

# On copie le code de l'API et le modèle
COPY src/app.py /app/src/app.py
COPY model/model.joblib /app/model/model.joblib

# On expose le port
EXPOSE 8000

# Lancement d'Uvicorn
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]

from fastapi import FastAPI

app = FastAPI(title="Prosys API", version="1.0")

@app.get("/")
def read_root():
    return {"mensaje": "¡Bienvenido al backend de Prosys - Sistema Experto conectado con éxito!"}
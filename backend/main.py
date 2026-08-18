from fastapi import FastAPI

app = FastAPI(title="Fraud Defense Lab API")

@app.get("/")
def read_root():
    return {"message": "Hello World from FastAPI Backend"}

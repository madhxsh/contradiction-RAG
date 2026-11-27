import os

import uvicorn
from fastapi import FastAPI
from gradio import mount_gradio_app

from app import demo


app = FastAPI(title="Contradiction RAG")


@app.get("/health")
def health():
    return {"status": "ok", "service": "contradiction-rag"}


app = mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        reload=False,
    )

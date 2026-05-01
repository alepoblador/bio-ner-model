import uvicorn
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, BackgroundTasks

from app.ner import load_model, list_entities
from app.models import ExtractRequest, ExtractResponse
from app.logs import write_json

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    app.state.ml_models = {}
    app.state.ml_models["ner"] = load_model()
    yield
    # Clean up the ML models and release the resources
    app.state.ml_models.clear()

app = FastAPI(
   lifespan=lifespan,
   dependencies=[]
)

@app.get("/")
def read_root():
  return {"message": "Hello"}

@app.post("/extract", response_model=ExtractResponse)
def post_extract(request: ExtractRequest, background_tasks: BackgroundTasks):
    start_time = time.perf_counter()
    entities = list_entities(
        request.texts,
        app.state.ml_models["ner"]["tokenizer"],
        app.state.ml_models["ner"]["model"],
    )
    processing_time = time.perf_counter() - start_time
    
    for doc_id, extracted_entities in zip(request.doc_ids, entities):
       background_tasks.add_task(
          write_json,
          doc_id,
          len(extracted_entities),
          processing_time
      )
    
    return {
      "doc_ids": request.doc_ids,
      "entities": entities
    }

# Check if the script is executed directly
if __name__ == "__main__":
    # Run the app with uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
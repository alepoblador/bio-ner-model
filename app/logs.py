import json
import time
from datetime import datetime
from fastapi import Response, BackgroundTasks

from app.models import ExtractRequest, ExtractResponse

def write_json(doc_id, entity_count, processing_time: float):
   log = {
     "doc_id": doc_id,
     "entity_count": entity_count,
     "processing_time_ms": processing_time,
     "timestamp": datetime.now().timestamp(),
   }
   with open('logs.jsonl', 'a') as file:
    file.write(json.dumps(log) + '\n') 
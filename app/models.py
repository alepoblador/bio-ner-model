from pydantic import BaseModel, Field
from typing import List, Annotated, Optional

class Entity(BaseModel):
  text: str                # the surface form e.g. "metformin"
  label: str               # e.g. "TREATMENT", "DISEASE"
  start: int               # character offset in original text
  end: int                 # character offset in original text
  score: float             # confidence of the prediction

ValidString = Annotated[str, Field(min_length=10, max_length=2000)]

class ExtractRequest(BaseModel):
  texts: list[ValidString]
  doc_ids: list[str | None]

class ExtractResponse(BaseModel):
  entities: list[list[Entity]]
  doc_ids: list[str | None]
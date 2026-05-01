import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from itertools import groupby

from app.models import Entity

MODEL = "d4data/biomedical-ner-all"
DEVICE = "cpu"

def load_model():
  tokenizer = AutoTokenizer.from_pretrained(MODEL)
  model = AutoModelForTokenClassification.from_pretrained(MODEL)
  return {
    "tokenizer": tokenizer,
    "model": model
  }

def list_entities(texts: list[str], tokenizer, model):
  encoding = tokenizer(
    texts,
    padding=True, 
    truncation=True,
    max_length=512, 
    return_tensors="pt"
  ).to(DEVICE)

  # forward pass
  with torch.no_grad():
    output = model(**encoding)
    # output.logits shape: (1, 8, num_labels)

  probs = torch.softmax(output.logits, dim=-1)
  # same shape (1, 8, num_labels) — now probabilities
  predictions = torch.argmax(probs, dim=-1)
  # shape: (1, 8) — one label index per token
  
  result = []
  for text_id, text in enumerate(texts):
    tokens = encoding.tokens(text_id)
    word_ids = encoding.word_ids(text_id)

    tokens_raw = []
    for token_id, word_id in enumerate(word_ids):
      if word_id is None:
        continue
      predicted_label_id = predictions[text_id][token_id]
      prob = probs[text_id][token_id][predicted_label_id].item()
      label = model.config.id2label[predicted_label_id.item()]
      token_to_chars = encoding.token_to_chars(text_id, token_id)

      if label == 'O':
        continue

      tokens_raw.append(
        (
          token_id,
          tokens[token_id],
          word_id,
          label,
          prob,
          token_to_chars
        )
      )

    entities = reassemble_bio(text, tokens_raw)
    result.append([
      Entity(
        label=e[0],
        start=e[1],
        end=e[2],
        text=e[3],
        score=e[4]
      )
      for e in entities
    ])
    
  return result

def reassemble_bio(text, tagged_tokens):
    """
    Reassembles BIO tagged tokens into cohesive entities.
    """
    result = []
    current_entity = []
    current_tag = None
    current_start, current_end = 0, 0

    for token_id, token, word_id, label, prob, span in tagged_tokens:
        if label.startswith("B-"):
            # If a new entity starts, save the previous one
            if current_tag is not None:
                result.append((current_tag, current_start, current_end, text[current_start:current_end], current_prob))
            current_entity = [token]
            current_tag = label[2:]  # Remove the 'B-' prefix
            current_start = span.start
            current_end = span.end
            current_prob = prob
        elif label.startswith("I-") and current_tag is not None:
            # Continue the current entity
            current_entity.append(token)
            current_end = span.end
        else:
            # 'O' label or unexpected 'I-' without preceding 'B-'
            if current_tag is not None:
                result.append((current_tag, current_start, current_end, text[current_start:current_end], current_prob))
            current_entity = []
            current_tag = None

    # Append the last entity
    if current_tag is not None:
        result.append((current_tag, current_start, current_end, text[current_start:current_end], current_prob))
    
    return result
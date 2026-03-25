import torch
import torch.nn as nn
from torchcrf import CRF
import pickle
import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

# Model implementation (must match training exactly)
class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tagset_size, embedding_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            bidirectional=True,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, tagset_size)
        self.crf = CRF(tagset_size)

    def forward(self, x, tags=None):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        emissions = self.fc(lstm_out)
        
        # Emissions shape: (batch, seq, tags)
        # torchcrf expects (seq, batch, tags)
        emissions = emissions.permute(1, 0, 2)
        
        seq_len, batch_size = emissions.shape[:2]
        mask = torch.ones(seq_len, batch_size, dtype=torch.bool).to(x.device)

        if tags is not None:
            tags = tags.permute(1, 0)
            loss = -self.crf(emissions, tags, mask=mask)
            return loss.mean()
        else:
            return self.crf.decode(emissions, mask)

app = FastAPI(title="BiLSTM-CRF NER Land Records")

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and resources
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global variables for model resources
model = None
word2id = None
tag2id = None
id2tag = None

@app.on_event("startup")
async def startup_event():
    global model, word2id, tag2id, id2tag
    try:
        # Paths relative to c:\Users\Hp\NLProject
        with open("model/word2id.pkl", "rb") as f:
            word2id = pickle.load(f)
        with open("model/tag2id.pkl", "rb") as f:
            tag2id = pickle.load(f)
        
        id2tag = {v: k for k, v in tag2id.items()}
        
        model = BiLSTM_CRF(
            vocab_size=len(word2id),
            tagset_size=len(tag2id)
        ).to(device)
        
        # Load weights
        model_path = "model/bilstm_crf_multilingual.pt"
        if not os.path.exists(model_path):
             model_path = "model/bilstm_crf_weights.pt"
             
        state_dict = torch.load(model_path, map_location=device)
        
        # Map parameter names if necessary (handles mismatch between different CRF libraries)
        final_state_dict = {}
        mapping = {
            "crf.trans_matrix": "crf.transitions",
            "crf.start_trans": "crf.start_transitions",
            "crf.end_trans": "crf.end_transitions"
        }
        for k, v in state_dict.items():
            new_key = mapping.get(k, k)
            final_state_dict[new_key] = v

        model.load_state_dict(final_state_dict)
        model.eval()
        print(f"Server started. Model loaded from {model_path}")
    except Exception as e:
        print(f"Error loading model: {str(e)}")

class PredictionRequest(BaseModel):
    text: str

class Entity(BaseModel):
    word: str
    tag: str

@app.post("/predict", response_model=List[Entity])
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model storage not initialized")
    
    tokens = request.text.strip().split()
    if not tokens:
        return []
    
    # Prepare input sequence
    unk_id = word2id.get("<UNK>", 1)
    x = [word2id.get(tok, unk_id) for tok in tokens]
    x_tensor = torch.tensor([x], dtype=torch.long).to(device)
    
    with torch.no_grad():
        tag_ids_batch = model(x_tensor)
        # model returns list[list[int]] for batch (Viterbi via CRF.decode)
        predicted_tags = [id2tag.get(tid, "O") for tid in tag_ids_batch[0]]
    
    return [Entity(word=t, tag=p) for t, p in zip(tokens, predicted_tags)]

# Static files mount
static_path = "static"
if not os.path.exists(static_path):
    os.makedirs(static_path)

app.mount("/", StaticFiles(directory=static_path, html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

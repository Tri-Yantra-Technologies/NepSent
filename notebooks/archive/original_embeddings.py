import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel

# Load your preprocessed text
df = pd.read_csv("/kaggle/input/sentimentanalysisnepalidataset/final_preprocessed.csv")
df = df[df["preprocessed"].apply(lambda x: isinstance(x, str))]
texts = df["preprocessed"].tolist()


# E5-Large
print("🔵 Encoding with E5-large")
model_e5 = SentenceTransformer("intfloat/e5-large")
emb_e5 = model_e5.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)
np.save("emb_e5_large.npy", emb_e5)

# LaBSE
print("🟣 Encoding with LaBSE")
model_labse = SentenceTransformer("sentence-transformers/LaBSE")
emb_labse = model_labse.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)
np.save("/kaggle/working/emb_labse.npy", emb_labse)

# --------------------------------------
# 3. DistilUSE Multilingual
# --------------------------------------
print("🟡 Encoding with DistilUSE Multilingual")
model_use = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v1")
emb_use = model_use.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)
np.save("/kaggle/working/emb_distiluse.npy", emb_use)

# --------------------------------------
# 4. IndicBERT-v2
# --------------------------------------
print("🟢 Encoding with IndicBERT-v2")
tokenizer_indic = AutoTokenizer.from_pretrained("ai4bharat/indic-bert")
model_indic = AutoModel.from_pretrained("ai4bharat/indic-bert")
model_indic.eval()

def get_indic_embeddings(texts, tokenizer, model):
    embeddings = []
    for text in tqdm(texts):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        embeddings.append(emb)
    return np.array(embeddings)

emb_indic = get_indic_embeddings(texts, tokenizer_indic, model_indic)
np.save("/kaggle/working/emb_indicbert.npy", emb_indic)

# --------------------------------------
# 5. XLM-R (mean pooled)
# --------------------------------------
print("🔴 Encoding with XLM-Roberta")
tokenizer_xlmr = AutoTokenizer.from_pretrained("xlm-roberta-base")
model_xlmr = AutoModel.from_pretrained("xlm-roberta-base")
model_xlmr.eval()

def get_xlmr_embeddings(texts, tokenizer, model):
    embeddings = []
    for text in tqdm(texts):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        embeddings.append(emb)
    return np.array(embeddings)

emb_xlmr = get_xlmr_embeddings(texts, tokenizer_xlmr, model_xlmr)
np.save("/kaggle/working/emb_xlmr.npy", emb_xlmr)

print("✅ All embeddings saved as .npy files")

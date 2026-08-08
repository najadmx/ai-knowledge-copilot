import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from models import embedding_model

# model=SentenceTransformer("all-MiniLM-L6-v2")
# chunks=np.load("indexes/chunks.npy",allow_pickle=True)
# index=faiss.read_index("indexes/faiss.index")
model=embedding_model()
def retrieve(query,k=3):
    chunks=np.load("indexes/chunks.npy",allow_pickle=True)
    index=faiss.read_index("indexes/faiss.index")
    xq=model.encode([query]).astype('float32')
    D,I=index.search(xq,k)
    result=[]
    for i in I[0]:
        result.append(chunks[i])
    return result

import faiss
import numpy as np

# chunks=np.load("data/processed/module3-chunks.npy",allow_pickle=True)
# embeddings=np.load("data/processed/module3-embeddings.npy")

# d=embeddings.shape[1]

# index=faiss.IndexFlatL2(d)

# index.add(embeddings)
# faiss.write_index(index,"indexes/faiss.index")

# np.save("indexes/chunks.npy",chunks)

import faiss
import numpy as np
def vectorize(filename):
    chunks=np.load(f"data/processed/{filename}-chunks.npy",allow_pickle=True)
    embeddings=np.load(f"data/processed/{filename}.npy")

    d=embeddings.shape[1]

    index=faiss.IndexFlatL2(d)

    index.add(embeddings)
    faiss.write_index(index,f"indexes/faiss.index")

    np.save(f"indexes/chunks.npy",chunks)
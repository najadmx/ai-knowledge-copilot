from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = np.load("data/processed/exp_2_3_chunks.npy",allow_pickle=True)
embeddings = np.load("data/processed/exp_2_3.npy")

query = input("Enter user query: ")
query_embeddings = model.encode(query,show_progress_bar=False,normalize_embeddings=True)

similarity = np.dot(embeddings,query_embeddings)
top_k = 3
top_indices = np.argsort(similarity)[::-1][:3]

print("\nResult")
print("Top results:\n\n")
for index in top_indices:
    print(f"Chunks: {chunks[index]}\n")
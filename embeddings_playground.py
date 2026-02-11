from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer("all-MiniLM-L6-v2")

s1 = "Hello world"
s2 = "Hello"
s3 = "Goodbye"

embeddings = model.encode([s1,s2,s3],
show_progress_bar=False,normalize_embeddings=True)
# print(embeddings.shape)

cos_sim = np.dot(embeddings,embeddings.T)
print(cos_sim)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# load local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Eigenvalues are important in linear algebra",
    "Matrices are used to solve linear equations",
    "Neural networks learn patterns from data"
]

# generate embeddings
embeddings = model.encode(texts)

# cosine similarity
similarity_matrix = cosine_similarity(embeddings)

print("Cosine Similarity Matrix:\n")
for row in similarity_matrix:
    print([round(val, 3) for val in row])
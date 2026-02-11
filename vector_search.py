'''
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Eigenvalues are important in linear algebra",
    "Matrices are used to solve linear equations",
    "Neural networks learn patterns from data",
    "Machine learning uses data to make predictions",
    "Hello world is a common programming example"
]

embeddings = model.encode(texts,show_progress_bar=False,normalize_embeddings=True)

query = input("Enter user query: ")

query_embedding = model.encode(query,show_progress_bar=False,normalize_embeddings=True)

cos_sim = np.dot(embeddings,query_embedding)

print(cos_sim)

top_indices = np.argsort(cos_sim)[::-1][:3]
print(top_indices)

print("\nQuery: ",query)
print("\nTop results: \n")
for i in top_indices:
    print(f"Scores: {cos_sim[i]:.3f} | Text: {texts[i]} ")
'''

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = ["Oxidation is the loss of electrons, while reduction is the gain of electrons.",
         "In an electrochemical cell, chemical energy is converted into electrical energy",
         "The electrode where oxidation occurs is called the anode.",
         "The electrode where reduction occurs is called the cathode.",
         "Electrons flow from the anode to the cathode through the external circuit."]

embeddings = model.encode(texts,show_progress_bar=False,normalize_embeddings=True)

query = input("Enter user query: ")
query_embedding = model.encode(query,show_progress_bar=False,normalize_embeddings=True)

similarity = np.dot(embeddings,query_embedding)

top_k = 3

top_indices = np.argsort(similarity)[::-1][:top_k]

print("\nResult")
print("\nTop similarity\n")
for i in top_indices:
    print(f"Similarity Score: {similarity[i]:.3f} | Text: {texts[i]}")
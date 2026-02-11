from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

reader = PdfReader("data/raw/exp_2_3.pdf")

text = ""

for page in reader.pages:
    text+=page.extract_text()+"\n"
text = text.replace("\n\n","\n").strip()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100,
)
chunks = splitter.split_text(text)
print("Total chunks: ",len(chunks))

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks,show_progress_bar=False,normalize_embeddings=True)
np.save("data/processed/exp_2_3.npy",embeddings)
np.save("data/processed/exp_2_3_chunks.npy",np.array(chunks,dtype=object))

    
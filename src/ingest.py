from pathlib import Path
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from models import embedding_model

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def ingesting(file_path):
    file_path = Path(file_path)

    reader = PdfReader(file_path)

    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    model = embedding_model()
    embeddings = model.encode(
        chunks,
        show_progress_bar=False,
        normalize_embeddings=True
    )

    np.save(PROCESSED_DIR / f"{file_path.stem}.npy", embeddings)
    np.save(
        PROCESSED_DIR / f"{file_path.stem}-chunks.npy",
        np.array(chunks, dtype=object)
    )
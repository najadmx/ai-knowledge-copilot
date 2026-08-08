from sentence_transformers import SentenceTransformer
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

@st.cache_resource
def embedding_model():
    return SentenceTransformer("All-MiniLM-L6-v2")
def groq_client():
    return Groq(api_key=os.getenv("GROQ_API_KEY"))
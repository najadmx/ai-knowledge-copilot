from src.retrieve import retrieve
from src.llm import ask_llm

def answer(query):
    docs=retrieve(query)
    context="\n".join(docs)
    return ask_llm(context,query)

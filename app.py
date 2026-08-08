import streamlit as st
import time
from pathlib import Path
from src.ingest import ingesting
from src.vector_store import vectorize
from src.retrieve import retrieve
from src.rag import answer

st.title("AI Knowledge Copilot")

if "files_uploaded" not in st.session_state:
    uploaded_files=st.file_uploader("Upload Your Files",
                                    type=".pdf",
                                    accept_multiple_files=True)
    if uploaded_files:
        st.session_state.files_uploaded=True

        UPLOAD_DIR=Path("data/raw")
        UPLOAD_DIR.mkdir(parents=True,exist_ok=True)

        for file in uploaded_files:
            save_path=UPLOAD_DIR / file.name
            
            with open(save_path,"wb") as f:
                f.write(file.getbuffer())
            ingesting(save_path)
            # print(Path(file.name).stem)
            vectorize(Path(file.name).stem)

        with st.status("Processing PDF ...",expanded=True) as status:
            st.write("Reading PDF ...")
            time.sleep(2)

            st.write('Extracting Text ...')
            time.sleep(2)

            st.write("Creating Chunks ...")
            time.sleep(2)

            st.write("Generating Embeddings ...")
            time.sleep(2)
            
            st.write("Creating FAISS Index ...")
            time.sleep(2)

            status.update(label="Done!",state="complete")

        time.sleep(1)
        st.rerun()

else:
    if "messages" not in st.session_state:
        st.session_state.messages=[]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Ask something about your documents...")

    if prompt:
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        # Temporary response
        
        response = answer(prompt)

        with st.chat_message("assistant"):
            st.write(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

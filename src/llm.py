import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

def ask_llm(context,query):
    prompt=f"""
        You are given context and the question. answer the query from the context only. If you
        cannot form an answer with the context, say "I dont know"
        
        Context: {context}

        query: {query}
        
        Answer:"""
    groq_api_key=os.getenv("GROQ_API_KEY")
    client=Groq(api_key=groq_api_key)

    chat_completion=client.chat.completions.create(
        messages=[
            {"role":"user",
             "content":prompt
             }
        ],
        model="llama-3.3-70b-versatile",
    )
    return chat_completion.choices[0].message.content


    # response=requests.post("http://localhost:11434/api/generate",
    #                        json={
    #                            "model":"llama3:8b",
    #                            "prompt":prompt,
    #                            "stream":False
    #                        })
    

    # print(response.status_code)
    # print(response.text)

    # result = response.json()

    # if response.status_code != 200:
    #     return result.get("error", "Unknown error")

    # return result["response"]

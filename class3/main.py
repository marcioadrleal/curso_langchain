from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

openai_api_key = os.getenv("OPEN_AI_API_KEY")


embeddings = OpenAIEmbeddings(
    api_key=openai_api_key
)

def create_vector_from_yt_url(video_url) -> FAISS:
    loader = YoutubeLoader.from_youtube_url(video_url,language="pt")
    transcript = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
    docs = text_splitter.split_documents(transcript)
    db = FAISS.from_documents(docs,embeddings)
    return db

def get_response_from_query(db, query,k = 4):
    docs = db.similarity_search(query,k=k)
    docs_page_content = " ".join([d.page_content for d in docs])
    llm = ChatOpenAI(
        model="gpt-3.5-turbo" ,
        temperature=0.7 ,
        openai_api_key=openai_api_key
    )
    chat_template = ChatPromptTemplate.from_messages(
      [
          ( 
              "user" , 
              """Você é um assistente IA que responde perguntas sobre vídeos do youtube baseado 
              na transcrição do vídeo

              Responda a seguinte pergunta: {pergunta}
              Procurando nas seguintes transcrições: {docs}

              Use somente informações da transcrição para responder a pergunta, Se você não sabe, responda
              com "Eu não sei"

              Suas respostas devem ser bem detalhadas e verbosas.
              """,
          )
      ]

    )
    chain = chat_template | llm | StrOutputParser()
    response = chain.invoke({
    "pergunta": query,
    "docs": docs_page_content
    })

    return response, docs

db = create_vector_from_yt_url("https://www.youtube.com/watch?v=Nu5gyrpaivE")
response , docs = get_response_from_query( db , "O que é falado sobre controle de preços?")
print(response)

    

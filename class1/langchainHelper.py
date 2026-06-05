from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



load_dotenv()

openai_api_key = os.getenv("OPEN_AI_API_KEY")

def generate_company_name(ciaName):
    llm = ChatOpenAI(
        model="gpt-3.5-turbo" ,
        temperature=0.7 ,
        openai_api_key=openai_api_key
    )
    chat_template = ChatPromptTemplate.from_messages(
      [
          ( 
              "system" , 
              "Você é um assistente IA que sempre responde em português do Brasil",
          ),
          (
              "human",
              "Gere 5 ideias de nomes para empresas no segmento {segmento}",
          ),
      ]

    )
    chain = chat_template | llm | StrOutputParser()
    
    response = chain.invoke({"segmento":ciaName})
    return response


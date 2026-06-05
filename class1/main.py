from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

openai_api_key = os.getenv("OPEN_AI_API_KEY")

def generate_company_name():
    llm = ChatOpenAI(
        model="gpt-3.5-turbo" ,
        temperature=0.7 ,
        openai_api_key=openai_api_key
    )
    company_name = llm.invoke(
        [
            SystemMessage(
                content="Você é um assistente IA que sempre responde em Português do Brasil"
            ),
            HumanMessage(
                content="Gere 5 ideias de nomes para empresas no semento Pets"
            ),
        ]   
    )
    return company_name

print(generate_company_name())
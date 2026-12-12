"""
Assistente RAG de Políticas Internas (RH)
- Streamlit (interface)
- LangChain com LCEL (orquestração)
- FAISS (banco vetorial)
- GoogleGemini (embeddings + LLM)
"""

import streamlit as st #criar interface 
from dotenv import load_dotenv #carregar variáveis de ambiente
from langchain_community.document_loaders import PyPDFLoader #carregar documentos PDF
from langchain_text_splitters import RecursiveCharacterTextSplitter #dividir documentos em partes menores    
from langchain_community.vectorstores import FAISS #armazenar vetores
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser #transforma a saida em um texto limpo

load_dotenv()

#Lógica do contexto do RAG
def carregar_pdf(): #ler o pdf e extrair o texto do pdf
    pdf_loader = PyPDFLoader("politica_rh.pdf")
    texto = pdf_loader.load()
    return texto

texto_pdf = carregar_pdf()

def separar_em_blocos(texto_pdf):
    separador = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200)
    lista_blocos = separador.split_documents(texto_pdf)
    return lista_blocos   
     
#print(texto_pdf)
lista_blocos = separar_em_blocos(texto_pdf)
#print(len(lista_blocos))
#print(lista_blocos[0])
@st.cache_resource
def criar_banco_vetores(lista_bloco):
    ferramenta_embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    banco_vetores = FAISS.from_documents(lista_blocos, ferramenta_embedding)
    return banco_vetores

banco_vetores = criar_banco_vetores(lista_blocos)

#Lógica do agente   de IA

def criar_chain_agente():
    prompt_template = ChatPromptTemplate.from_template ( """Voce é um assistente de politicas de RH, responds as perguntas da politica interna da empresa: 
    Use apenas as informações do contexto para responder. Se não encontrar as respostas, diga claramente que não sabe responder.
    Responda em Portugues do Brasil de forma clara e objetiva
    Contexto: {context}
    A pergunta: {question}
    Resposta:
    """)  

    buscador_contexto = banco_vetores.as_retriever() #Basicamente cria uma funçãoq eu vai receber um parametro dos textos que vieram para ela
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

    #chain = ( passo1 | passo2 | passo3 | passo4 )
    chain = ({"context": buscador_contexto, "question": RunnablePassthrough()} #essa função pega o passo anterior e retepe no lugar onde ele estar. Ou seja, está pegando o testo que o usuario escreveu
             | prompt_template
             | llm 
             | StrOutputParser() )

    return chain


# ============================================================
# INTERFACE
# ============================================================

st.title("Assistente RAG — Políticas Internas")

# carregar chain e vector store
chain = criar_chain_agente()

# inicia a lista de mensagens
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# exibe as mensagens na tela
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Pergunte sobre as políticas da empresa...")
if prompt :
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Buscando..."):
            answer = chain.invoke(prompt)
            st.write(answer)

    st.session_state["messages"].append({"role": "assistant", "content": answer})
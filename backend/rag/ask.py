import os
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

# Load FAISS vector store
def load_vectorstore():
    return FAISS.load_local("rag/faiss_index", OpenAIEmbeddings(), allow_dangerous_deserialization=True)

# Build RAG chain
def get_rag_chain():
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt_template = PromptTemplate.from_template(
        """
        You are a helpful cybersecurity assistant. Use the following extracted information from internal documents to answer the user's question.
        
        Context:
        {context}
        
        Question:
        {question}
        """
    )

    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template},
        return_source_documents=True
    )

    return qa_chain

# ✅ This must be defined at the top level
def ask_question(question: str):
    chain = get_rag_chain()
    result = chain(question)
    return result["result"]

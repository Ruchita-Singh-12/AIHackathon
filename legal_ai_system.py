import streamlit as st
from pdfminer.high_level import extract_text
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
import tempfile
import os
import httpx

# Disable SSL verification if needed
client = httpx.Client(verify=False)

# LLM and Embeddings setup
llm = ChatOpenAI(
    base_url="https://api.openai.com/v1",
    model="gpt-4",
    api_key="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",
    http_client=client
)
embedding_model = OpenAIEmbeddings(
    base_url="https://api.openai.com/v1",
    model="text-embedding-3-small",
    api_key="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",
    http_client=client  
)
st.set_page_config(page_title="Legal Document Analysis", page_icon="⚖️")    
st.title("⚖️ Legal Document Analysis System")
upload_file = st.file_uploader("Upload a legal document (PDF)", type=["pdf"])   
if upload_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(upload_file.read())
        temp_file_path = temp_file.name

    # Extract text from PDF
    raw_text = extract_text(temp_file_path)

    # Clean up temporary file
    os.remove(temp_file_path)

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = text_splitter.split_text(raw_text)

    # Create vector store
    vector_store = Chroma.from_texts(
        texts,
        embedding_model,
        persist_directory="legal_vector_store"
    )
    vector_store.persist()

    # Create RetrievalQA chain
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # User query input
    user_query = st.text_input("Enter your legal question:")
    if user_query:
        response = qa_chain.run(user_query)
        st.subheader("Answer:")
        st.write(response['result'])
        st.subheader("Source Documents:")
        for doc in response['source_documents']:
            st.write(doc.page_content)
    else:
        st.info("Please enter a question to get started.")

#changed code

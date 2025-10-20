import os
import streamlit as st
from urllib.error import HTTPError
from tqdm import tqdm
import arxiv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# Function to search for papers on arXiv
def search_papers(topic, max_results=15):
    client = arxiv.Client()
    search = arxiv.Search(query=topic, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    results = list(client.results(search))
    return results

def get_paper_title(paper_id):
    search = arxiv.Search(id_list=[paper_id])
    paper = next(search.results())
    return paper.title

# Function to download papers from arXiv
def download_papers(topic, paper_ids):
    folder = os.path.join("papers", topic)
    os.makedirs(folder, exist_ok=True)
    
    for paper_id in tqdm(paper_ids, desc="Downloading papers"):
        try:
            paper = next(arxiv.Client().results(arxiv.Search(id_list=[paper_id])))
            filename = f"{get_paper_title(paper_id)}.pdf"
            paper.download_pdf(dirpath=folder, filename=filename)
            print(f"Downloaded: {filename}")
        
        except HTTPError as e:
            print(f"Failed to download {paper_id}: HTTP Error {e.code} - {e.reason}")
        
        except Exception as e:
            print(f"An unexpected error occurred with {paper_id}: {e}")

# Function to process papers and create a FAISS index
def process_papers(topic):
    data_path = os.path.join("papers", topic)
    DB_FAISS_PATH = 'vectorstore'
    
    loader = DirectoryLoader(data_path, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    
    return db

# Combined function to search, download, and process papers
def search_download_process(topic):
    results = search_papers(topic)
    paper_ids = [result.get_short_id() for result in results]
    download_papers(topic, paper_ids)
    db = process_papers(topic)
    return db, results

# Streamlit UI
st.title("Research Paper Analysis")

if "paper_ids" not in st.session_state:
    st.session_state.paper_ids = []

topic = st.text_input("Enter the topic you want to research on:")

if st.button("Search"):
    if not topic:
        st.warning("Please enter a topic to search.")
    else:
        with st.spinner("Searching, downloading, and processing papers..."):
            try:
                db, results = search_download_process(topic)
                st.success(f"Found and processed {len(results)} papers.")

                st.write("Papers:")
                for result in results:
                    st.write(f"- {result.title}")

            except Exception as e:
                st.error(f"An error occurred: {e}")

question = st.text_input("Enter your question:")

if st.button("Get Answer"):
    try:
        embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
        db = FAISS.load_local('vectorstore', embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Error loading FAISS index: {e}")
        db = None
    
    if db:
        llm = Ollama(model="llama3.1:8b")
        
        prompt = ChatPromptTemplate.from_template('''
        Answer the following question based on the provided context.
        Think step by step before providing a detailed answer.
        I will tip you $1000 if the user finds the answer helpful.
        <context>
        {context}
        </context>
        Question: {input}
        ''')
        
        doc_chain = create_stuff_documents_chain(llm, prompt)
        retriever = db.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, doc_chain)
        
        response = retrieval_chain.invoke({"input": question})
        st.write("Answer:")
        st.write(response["answer"])

import os
import streamlit as st
from urllib.error import HTTPError
from tqdm import tqdm
import arxiv

# Fixed imports for LangChain - using community and core modules
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Import with fallbacks for text splitter
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Manual implementation if package not available
    from typing import List
    
    class RecursiveCharacterTextSplitter:
        def __init__(self, chunk_size=1000, chunk_overlap=200, length_function=len, separators=None):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
            self.length_function = length_function or len
            self.separators = separators or ["\n\n", "\n", " ", ""]
        
        def split_documents(self, documents: List[Document]) -> List[Document]:
            """Split documents into chunks."""
            split_docs = []
            for doc in documents:
                chunks = self._split_text(doc.page_content)
                for i, chunk in enumerate(chunks):
                    split_docs.append(Document(
                        page_content=chunk,
                        metadata={**doc.metadata, "chunk": i}
                    ))
            return split_docs
        
        def _split_text(self, text: str) -> List[str]:
            """Split text into chunks with overlap."""
            chunks = []
            
            # Try to split by separators first
            for separator in self.separators:
                if separator in text:
                    segments = text.split(separator)
                    current_chunk = ""
                    
                    for segment in segments:
                        if self.length_function(current_chunk + separator + segment) <= self.chunk_size:
                            current_chunk += (separator + segment) if current_chunk else segment
                        else:
                            if current_chunk:
                                chunks.append(current_chunk)
                            current_chunk = segment
                    
                    if current_chunk:
                        chunks.append(current_chunk)
                    
                    # Apply overlap
                    if self.chunk_overlap > 0 and len(chunks) > 1:
                        overlapped_chunks = []
                        for i in range(len(chunks)):
                            if i == 0:
                                overlapped_chunks.append(chunks[i])
                            else:
                                overlap_text = chunks[i-1][-self.chunk_overlap:] if len(chunks[i-1]) > self.chunk_overlap else chunks[i-1]
                                overlapped_chunks.append(overlap_text + separator + chunks[i])
                        return overlapped_chunks
                    
                    return chunks if chunks else [text]
            
            # Fallback to simple character-based splitting
            words = text.split()
            current_chunk = ""
            
            for word in words:
                if self.length_function(current_chunk + " " + word) <= self.chunk_size:
                    current_chunk += (" " + word) if current_chunk else word
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = word
            
            if current_chunk:
                chunks.append(current_chunk)
            
            return chunks if chunks else [text]

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "paper_ids" not in st.session_state:
    st.session_state.paper_ids = []

if "db" not in st.session_state:
    st.session_state.db = None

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
    
    downloaded = 0
    for paper_id in tqdm(paper_ids, desc="Downloading papers"):
        try:
            paper = next(arxiv.Client().results(arxiv.Search(id_list=[paper_id])))
            # Clean filename to avoid OS issues
            title = get_paper_title(paper_id)
            # Remove special characters that might cause issues
            clean_title = "".join(c for c in title if c.isalnum() or c in (' ', '-', '_')).rstrip()[:100]
            filename = f"{clean_title}.pdf"
            paper.download_pdf(dirpath=folder, filename=filename)
            downloaded += 1
            print(f"Downloaded: {filename}")
        
        except HTTPError as e:
            print(f"Failed to download {paper_id}: HTTP Error {e.code} - {e.reason}")
        
        except Exception as e:
            print(f"An unexpected error occurred with {paper_id}: {e}")
    
    return downloaded

# Function to process papers and create a FAISS index
def process_papers(topic):
    data_path = os.path.join("papers", topic)
    DB_FAISS_PATH = os.path.join('vectorstore', topic.replace(' ', '_'))
    
    # Ensure the vectorstore directory exists
    os.makedirs(DB_FAISS_PATH, exist_ok=True)
    
    loader = DirectoryLoader(data_path, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if not documents:
        raise ValueError("No documents were loaded. Please check if PDFs exist in the directory.")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = text_splitter.split_documents(documents)
    
    # Try HuggingFaceEmbeddings first, fallback to simple embeddings if not available
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name='sentence-transformers/all-MiniLM-L6-v2',
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except ImportError:
        st.warning("Using fallback embeddings. Install sentence-transformers for better performance: pip install sentence-transformers")
        # Use a simple embedding fallback
        from langchain_community.embeddings import FakeEmbeddings
        embeddings = FakeEmbeddings(size=384)  # Simple random embeddings as fallback
    
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    
    return db

# Combined function to search, download, and process papers
def search_download_process(topic, max_results=15):
    results = search_papers(topic, max_results)
    
    if not results:
        st.error(f"No papers found for topic: {topic}")
        return None, []
    
    paper_ids = [result.get_short_id() for result in results]
    downloaded_count = download_papers(topic, paper_ids)
    
    if downloaded_count == 0:
        st.error("No papers could be downloaded. Please try a different topic.")
        return None, results
    
    db = process_papers(topic)
    return db, results

# Simplified function to generate response without complex chains
def generate_response(db, question, chat_history):
    try:
        llm = Ollama(
            model="llama3.1:8b",
            temperature=0.7,
            top_p=0.9,
            base_url="http://127.0.0.1:11434"  # Change to 11435 if using different port
        )
        
        # Build conversation history
        history_text = ""
        if len(chat_history) > 1:
            history_entries = []
            for m in chat_history[:-1]:  # Exclude current question
                role = "Human" if m['role'] == 'user' else "Assistant"
                history_entries.append(f"{role}: {m['content']}")
            history_text = "\n".join(history_entries)
        
        # Get relevant documents using direct similarity search
        relevant_docs = db.similarity_search(question, k=4)
        
        if not relevant_docs:
            return "I couldn't find relevant information in the papers to answer your question. Please try rephrasing or ask about topics covered in the papers."
        
        # Combine document contents
        context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Create the prompt
        prompt_template = ChatPromptTemplate.from_template('''You are a helpful research assistant analyzing academic papers.

{history_section}

Based on the following context from research papers, provide a detailed and accurate answer to the question.

Context from papers:
{context}

Question: {question}

Instructions:
1. Answer based ONLY on the information provided in the context
2. Be specific and cite relevant details from the papers
3. If the context doesn't contain enough information, say so
4. Provide a comprehensive but clear response

Answer:''')
        
        # Format the prompt
        history_section = f"Previous conversation:\n{history_text}\n" if history_text else ""
        
        formatted_prompt = prompt_template.format(
            history_section=history_section,
            context=context,
            question=question
        )
        
        # Generate response
        response = llm.invoke(formatted_prompt)
        
        return response
        
    except Exception as e:
        st.error(f"Error generating response: {str(e)}")
        
        # Even simpler fallback
        try:
            # Direct similarity search
            docs = db.similarity_search(question, k=2)
            
            if not docs:
                return "No relevant documents found for your question."
            
            context = "\n".join([doc.page_content[:500] for doc in docs])  # Limit context size
            
            simple_prompt = f"Based on this research paper content:\n{context}\n\nQuestion: {question}\n\nAnswer:"
            
            llm = Ollama(model="llama3.1:8b", base_url="http://127.0.0.1:11434")  # Change port if needed
            response = llm.invoke(simple_prompt)
            return response
            
        except Exception as fallback_error:
            return f"Error: Unable to generate response. Please ensure Ollama is running with the llama3.1:8b model. Error: {str(fallback_error)}"

# Streamlit UI
st.set_page_config(page_title="Research Paper Analysis Chatbot", page_icon="📚", layout="wide")
st.title("📚 Research Paper Analysis Chatbot")

# Sidebar for paper search
with st.sidebar:
    st.header("🔍 Paper Search")
    topic = st.text_input("Enter the topic you want to research on:", 
                         placeholder="e.g., 'deep learning for medical imaging'")
    
    max_papers = st.slider("Maximum papers to download", min_value=5, max_value=30, value=15)
    
    if st.button("Search and Process Papers", type="primary"):
        if not topic:
            st.warning("Please enter a topic to search.")
        else:
            with st.spinner("Searching, downloading, and processing papers..."):
                try:
                    db, results = search_download_process(topic, max_papers)
                    if db:
                        st.session_state.db = db
                        st.session_state.current_topic = topic
                        st.success(f"✅ Found and processed {len(results)} papers.")
                        
                        with st.expander("Papers found", expanded=True):
                            for i, result in enumerate(results, 1):
                                st.write(f"{i}. {result.title}")
                                st.caption(f"   Authors: {', '.join([author.name for author in result.authors[:3]])}")
                                
                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.exception(e)  # Show full traceback for debugging
    
    # Display current topic
    if hasattr(st.session_state, 'current_topic'):
        st.divider()
        st.info(f"Current topic: **{st.session_state.current_topic}**")
    
    st.divider()
    st.caption("💡 Tip: The chatbot uses the downloaded papers to answer your questions. Make sure to search and download papers before asking questions.")

# Main chat interface
st.write("### 💬 Chat")

# Check if database is loaded
if st.session_state.db is None:
    # Try to load existing vectorstore
    try:
        if os.path.exists('vectorstore'):
            # Get the most recent vectorstore
            subdirs = [d for d in os.listdir('vectorstore') if os.path.isdir(os.path.join('vectorstore', d))]
            if subdirs:
                latest_db_path = os.path.join('vectorstore', subdirs[-1])
                try:
                    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
                except ImportError:
                    from langchain_community.embeddings import FakeEmbeddings
                    embeddings = FakeEmbeddings(size=384)
                    st.info("Using fallback embeddings. Install sentence-transformers for better performance.")
                
                st.session_state.db = FAISS.load_local(latest_db_path, embeddings, allow_dangerous_deserialization=True)
                st.session_state.current_topic = subdirs[-1].replace('_', ' ')
                st.info(f"Loaded existing database for topic: {st.session_state.current_topic}")
    except Exception as e:
        st.info("No existing paper database found. Please search for papers using the sidebar.")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if question := st.chat_input("Ask a question about the papers:"):
    if st.session_state.db is None:
        st.error("⚠️ Please search and download papers first using the sidebar!")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": question})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(question)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing papers and generating response..."):
                response = generate_response(st.session_state.db, question, st.session_state.messages)
                
                if response:
                    st.markdown(response)
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    error_msg = "Failed to generate response. Please check if Ollama is running."
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer controls
col1, col2, col3 = st.columns([1, 1, 5])
with col1:
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

with col2:
    if st.button("Clear All Data"):
        st.session_state.messages = []
        st.session_state.db = None
        if hasattr(st.session_state, 'current_topic'):
            del st.session_state.current_topic
        st.rerun()

# Instructions
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. **Search Papers**: Enter a research topic in the sidebar and click "Search and Process Papers"
    2. **Wait for Processing**: The app will download and process the papers (this may take a few minutes)
    3. **Ask Questions**: Once papers are processed, ask questions in the chat
    4. **Get Answers**: The chatbot will answer based on the content of the downloaded papers
    
    **Requirements:**
    - Ollama must be running with the `llama3.1:8b` model installed
    - Run: `ollama pull llama3.1:8b` to install the model
    - Run: `ollama serve` to start the Ollama server
    """)

# Debug info (optional - remove in production)
with st.expander("🔧 Debug Info", expanded=False):
    st.write(f"Database loaded: {st.session_state.db is not None}")
    st.write(f"Messages in history: {len(st.session_state.messages)}")
    if hasattr(st.session_state, 'current_topic'):
        st.write(f"Current topic: {st.session_state.current_topic}")
    
    # Package versions for debugging
    st.write("\n**Package Versions:**")
    try:
        import langchain
        st.write(f"- langchain: {langchain.__version__}")
    except:
        st.write("- langchain: not found")
    
    try:
        import langchain_community
        st.write(f"- langchain_community: {langchain_community.__version__}")
    except:
        st.write("- langchain_community: version not available")
    
    try:
        import langchain_core
        st.write(f"- langchain_core: {langchain_core.__version__}")
    except:
        st.write("- langchain_core: version not available")
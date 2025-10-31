import os
import streamlit as st
from urllib.error import HTTPError
from tqdm import tqdm
import arxiv
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Try different embedding options
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    USE_HF_EMBEDDINGS = True
except ImportError:
    USE_HF_EMBEDDINGS = False

try:
    from langchain_community.embeddings import OllamaEmbeddings
    USE_OLLAMA_EMBEDDINGS = True
except ImportError:
    USE_OLLAMA_EMBEDDINGS = False

def get_embeddings():
    """Get the appropriate embeddings based on what's available"""
    if USE_HF_EMBEDDINGS:
        try:
            return HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': False}
            )
        except Exception as e:
            print(f"HuggingFace embeddings failed: {e}")
    
    if USE_OLLAMA_EMBEDDINGS:
        try:
            return OllamaEmbeddings(model="nomic-embed-text")
        except:
            try:
                return OllamaEmbeddings(model="all-minilm")
            except:
                print("Ollama embeddings not available")
    
    from langchain_community.embeddings import FakeEmbeddings
    return FakeEmbeddings(size=384)

# Initialize session state for memory and chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "paper_summary" not in st.session_state:
    st.session_state.paper_summary = None
if "current_topic" not in st.session_state:
    st.session_state.current_topic = None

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
    
    downloaded_papers = []
    for paper_id in tqdm(paper_ids, desc="Downloading papers"):
        try:
            paper = next(arxiv.Client().results(arxiv.Search(id_list=[paper_id])))
            filename = f"{get_paper_title(paper_id)}.pdf"
            paper.download_pdf(dirpath=folder, filename=filename)
            downloaded_papers.append({
                'title': paper.title,
                'authors': ', '.join([author.name for author in paper.authors]),
                'summary': paper.summary,
                'published': paper.published.strftime("%Y-%m-%d"),
                'url': paper.entry_id
            })
            print(f"Downloaded: {filename}")
        
        except HTTPError as e:
            print(f"Failed to download {paper_id}: HTTP Error {e.code} - {e.reason}")
        
        except Exception as e:
            print(f"An unexpected error occurred with {paper_id}: {e}")
    
    return downloaded_papers

# Function to process papers and create a FAISS index
def process_papers(topic):
    data_path = os.path.join("papers", topic)
    DB_FAISS_PATH = 'vectorstore'
    
    loader = DirectoryLoader(data_path, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    
    embeddings = get_embeddings()
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    
    return db, texts

# Function to generate comprehensive summary
def generate_comprehensive_summary(topic, papers_metadata, texts, llm):
    """Generate a detailed summary of all papers"""
    
    # Prepare context from the first chunks of each paper
    context_chunks = texts[:20]  # Use first 20 chunks for summary
    context = "\n\n".join([chunk.page_content for chunk in context_chunks])
    
    # Create paper list
    paper_list = "\n".join([
        f"- {p['title']} by {p['authors']} ({p['published']})"
        for p in papers_metadata
    ])
    
    summary_prompt = ChatPromptTemplate.from_template('''
    You are an expert research analyst. Create a comprehensive summary report of the following research papers on "{topic}".
    
    Papers analyzed:
    {paper_list}
    
    Context from papers:
    {context}
    
    Please provide a detailed summary that includes:
    
    1. **Executive Summary**: A brief overview of the main findings and themes across all papers
    
    2. **Key Research Themes**: Identify and explain the major themes and topics covered
    
    3. **Methodologies**: Summarize the main research methods and approaches used
    
    4. **Major Findings**: Detail the most significant discoveries and conclusions
    
    5. **Research Gaps**: Identify areas that need further research
    
    6. **Practical Applications**: Discuss real-world applications of the research
    
    7. **Future Directions**: Suggest potential future research directions
    
    8. **Contradictions or Debates**: Note any conflicting findings or debates between papers
    
    Make this comprehensive but well-organized and easy to understand.
    ''')
    
    summary_chain = summary_prompt | llm | StrOutputParser()
    
    summary = summary_chain.invoke({
        "topic": topic,
        "paper_list": paper_list,
        "context": context
    })
    
    return summary

# Combined function to search, download, and process papers
def search_download_process(topic):
    results = search_papers(topic)
    paper_ids = [result.get_short_id() for result in results]
    papers_metadata = download_papers(topic, paper_ids)
    db, texts = process_papers(topic)
    return db, results, papers_metadata, texts

# Helper function to format documents
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

# Main UI
st.title("🎓 Advanced Research Paper Analyzer")
st.markdown("*Analyze multiple papers, generate comprehensive summaries, and ask questions*")

# Sidebar for topic search and summary
with st.sidebar:
    st.header("📚 Research Topic")
    topic = st.text_input("Enter research topic:", key="topic_input")
    
    if st.button("🔍 Search & Analyze", type="primary"):
        if not topic:
            st.warning("Please enter a topic to search.")
        else:
            # Clear previous conversation if new topic
            if st.session_state.current_topic != topic:
                st.session_state.messages = []
                st.session_state.current_topic = topic
            
            with st.spinner("Searching, downloading, and processing papers..."):
                try:
                    db, results, papers_metadata, texts = search_download_process(topic)
                    st.success(f"✅ Found and processed {len(results)} papers.")
                    
                    # Display found papers
                    st.subheader("📄 Papers Found:")
                    for i, result in enumerate(results, 1):
                        st.write(f"{i}. {result.title}")
                    
                    # Generate comprehensive summary
                    with st.spinner("Generating comprehensive summary..."):
                        llm = Ollama(model="llama3.1:8b")
                        summary = generate_comprehensive_summary(topic, papers_metadata, texts, llm)
                        st.session_state.paper_summary = summary
                        
                        # Add summary to conversation
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"## 📊 Comprehensive Summary of {topic} Research\n\n{summary}"
                        })
                    
                    st.success("✅ Summary generated successfully!")
                    
                except Exception as e:
                    st.error(f"An error occurred: {e}")
    
    # Option to clear chat history
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        if st.session_state.paper_summary:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"## 📊 Comprehensive Summary\n\n{st.session_state.paper_summary}"
            })
        st.rerun()
    
    # Display current topic
    if st.session_state.current_topic:
        st.info(f"Current Topic: **{st.session_state.current_topic}**")

# Main chat interface
st.header("💬 Research Discussion")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask any question about the research..."):
    # Check if we have a processed topic
    if not st.session_state.current_topic:
        st.warning("Please search for a topic first using the sidebar.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Load vector store
                    embeddings = get_embeddings()
                    db = FAISS.load_local('vectorstore', embeddings, allow_dangerous_deserialization=True)
                    
                    # Setup LLM and retriever
                    llm = Ollama(model="llama3.1:8b")
                    retriever = db.as_retriever(search_kwargs={"k": 5})
                    
                    # Get conversation history
                    conversation_history = "\n".join([
                        f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content'][:500]}"
                        for msg in st.session_state.messages[-5:]  # Last 5 messages
                    ])
                    
                    # Enhanced prompt with conversation memory
                    qa_prompt = ChatPromptTemplate.from_template('''
                    You are an expert research assistant analyzing papers on "{topic}".
                    
                    Previous conversation context:
                    {conversation_history}
                    
                    Relevant excerpts from research papers:
                    {context}
                    
                    Current question: {question}
                    
                    Instructions:
                    1. Answer based on the research papers and our previous discussion
                    2. Be specific and cite findings when relevant
                    3. Maintain context from our conversation
                    4. If the question relates to something we discussed earlier, reference it
                    5. If information is not in the papers, clearly state that
                    
                    Provide a detailed, well-structured answer:
                    ''')
                    
                    # Create RAG chain
                    rag_chain = (
                        {
                            "context": retriever | format_docs,
                            "question": RunnablePassthrough(),
                            "topic": lambda x: st.session_state.current_topic,
                            "conversation_history": lambda x: conversation_history
                        }
                        | qa_prompt
                        | llm
                        | StrOutputParser()
                    )
                    
                    # Get response
                    response = rag_chain.invoke(prompt)
                    
                    # Display and save response
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    st.error(f"Error generating response: {e}")
                    st.info("Make sure you've searched for papers first and that Ollama is running.")

# Footer with statistics
if st.session_state.current_topic:
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Current Topic", st.session_state.current_topic)
    with col2:
        st.metric("Chat Messages", len(st.session_state.messages))
    with col3:
        st.metric("Session Time", datetime.now().strftime("%H:%M"))

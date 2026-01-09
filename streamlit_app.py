"""
Streamlit Chat Interface for RAG Search
Interactive UI with configurable API endpoint and index selection
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_backend import RAGSearchEngine

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Search Chat",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # API URL dropdown/input
    st.subheader("Search API Settings")
    
    default_api = os.getenv("SEARCH_API_URL", "http://localhost:8000/api/v1/search")
    api_options = [
        "http://localhost:8000/api/v1/search",
        "http://localhost:8001/api/v1/search",
        "http://localhost:8002/api/v1/search",
        "http://seyonazuresearchv2.southcentralus.azurecontainer.io/api/v1/search",
        "Custom"
    ]
    
    api_selection = st.selectbox(
        "Select API URL:",
        api_options,
        index=0 if default_api in api_options else len(api_options) - 1
    )
    
    if api_selection == "Custom":
        selected_api_url = st.text_input(
            "Enter custom API URL:",
            value=default_api
        )
    else:
        selected_api_url = api_selection
    
    # Index name dropdown
    st.subheader("Index Selection")
    default_index = os.getenv("INDEX_NAME", "bootcamp-embeddings-index1")
    index_options = [
        "bootcamp-embeddings-index1",
        "bootcamp-embeddings-index",
        "incident-embeddings-index1"
        
    ]
    
    index_selection = st.selectbox(
        "Select Index Name:",
        index_options,
        index=0 if default_index in index_options else len(index_options) - 1
    )
    
    if index_selection == "Custom":
        selected_index_name = st.text_input(
            "Enter custom index name:",
            value=default_index
        )
    else:
        selected_index_name = index_selection
    
    # Model selection
    st.subheader("Model Settings")
    default_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    model_options = [
        "mixtral-8x7b-32768",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "llama2-70b-4096",
        "gemma-7b-it",
        "openai/gpt-oss-120b"
    ]
    
    selected_model = st.selectbox(
        "Select Groq Model:",
        model_options,
        index=0 if default_model not in model_options else model_options.index(default_model)
    )
    
    # Advanced settings
    with st.expander("Advanced Settings"):
        top_k = st.slider("Number of documents to retrieve (top_k):", 1, 10, 5)
        temperature = st.slider("Temperature:", 0.0, 1.0, 0.7, 0.1)
        max_tokens = st.slider("Max tokens:", 256, 4096, 1024, 256)
    
    st.divider()
    
    # Initialize/Update RAG Engine button
    if st.button("🔄 Apply Settings", type="primary"):
        try:
            with st.spinner("Initializing RAG engine..."):
                st.session_state.rag_engine = RAGSearchEngine(
                    model_name=selected_model,
                    api_url=selected_api_url,
                    index_name=selected_index_name,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            st.success("✅ Settings applied successfully!")
        except Exception as e:
            st.error(f"❌ Error initializing RAG engine: {str(e)}")
    
    # Display current settings
    st.caption("Current Settings:")
    st.caption(f"🌐 API: {selected_api_url}")
    st.caption(f"📑 Index: {selected_index_name}")
    st.caption(f"🤖 Model: {selected_model}")
    
    st.divider()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Main title
st.title("🔍 RAG Search Chat Interface")
st.caption("Ask questions and get AI-powered answers based on your documents")

# Initialize RAG engine if not already done
if st.session_state.rag_engine is None:
    try:
        with st.spinner("Initializing RAG engine..."):
            st.session_state.rag_engine = RAGSearchEngine(
                model_name=selected_model,
                api_url=selected_api_url,
                index_name=selected_index_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
        st.success("✅ RAG engine initialized!")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("💡 Please check your .env file has GROQ_API_KEY set")
        st.stop()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources if available
        if "sources" in message and message["sources"]:
            with st.expander(f"📚 View {len(message['sources'])} Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}:**")
                    st.text(source.page_content[:300] + ("..." if len(source.page_content) > 300 else ""))
                    if source.metadata:
                        st.caption(f"📝 Metadata: {source.metadata}")
                    if i < len(message["sources"]):
                        st.divider()

# Chat input
if question := st.chat_input("Ask a question..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    
    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        try:
            # Update RAG engine settings if changed
            st.session_state.rag_engine.update_settings(
                api_url=selected_api_url,
                index_name=selected_index_name,
                model_name=selected_model,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Get response with spinner
            with st.spinner(f"🔍 Searching {selected_index_name}..."):
                result = st.session_state.rag_engine.query(question, top_k=top_k)
            
            # Display response
            message_placeholder.markdown(result["answer"])
            
            # Display sources
            if result["sources"]:
                with st.expander(f"📚 View {len(result['sources'])} Sources"):
                    for i, doc in enumerate(result["sources"], 1):
                        st.markdown(f"**Source {i}:**")
                        st.text(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))
                        if doc.metadata:
                            st.caption(f"📝 Metadata: {doc.metadata}")
                        if i < len(result["sources"]):
                            st.divider()
            
            # Add assistant response to chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })
            
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg,
                "sources": []
            })

# Footer with helpful info
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("💡 **Tip:** Adjust settings in the sidebar")
with col2:
    st.caption("🔄 Click 'Apply Settings' to reload engine")
with col3:
    st.caption("📚 Click 'View Sources' to see references")

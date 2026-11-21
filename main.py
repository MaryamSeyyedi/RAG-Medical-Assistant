import time
import uuid
import socket
from datetime import datetime
from dotenv import dotenv

import streamlit as st 
from groq import Groq

from src.medicalassistant import config, utils, retriever, reranker
from src.medicalassistant.chat_memory import (
    init_chat_table,
    save_message,
    load_messages,
    list_sessions,
    delete_session
)
from src.medicalassistant.monitoring import (
    start_monitoring_server,
    track_request,
    record_feedback,
    update_active_sessions,
    record_llm_model,
    get_average_response_time
)


load_dotenv()
init_chat_table()


# ============== Prometheus Monitoring ==============
MONITORING_PORT = 8000

def port_is_in_use(port: int) -> bool:
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0
    
if not port_is_in_use(MONITORING_PORT):
    start_monitoring_server(port=MONITORING_PORT)
    print(f"monitoring server started on port {MONITORING_PORT}")
else:
    print(f"monitoring is already running on {MONITORING_PORT}")
    

# ============== LLM setup ==============
groq_client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

def groq_generate(prompt: str, model_name: str | None = None) -> str:
    
    if groq_client is None:
        return f"please set GROQ_API_KEY in .env file"
    model_name = model_name or config.GROQ_MODEL_NAME
    response = groq_client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()


# ============== Streamlit config ==============

st.set_page_config(page_title="Medical RAG Assistant", layout="centered")
st.title("Medical RAG Assistant")
st.markdown("Ask your medical questions. The app retrieves verified FAQ knowledge and answers contextually.")

# ============== Session State ==============

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_selected" not in st.session_state:
    st.session_state.session_selected = "new"
if "last_selected_session" not in st.session_state:
    st.session_state.last_selected_session = "New Session"
if "delete_triggered" not in st.session_state:
    st.session_state.delete_triggered = False
if "session_start_time" not in st.session_state:
    st.session_state.session_start_time = datetime.now()
    
# ============== Sidebar ==============

with st.sidebar:
    st.header("Settings")
    
    chat_memory_enabled = st.checkbox("Enable chat memory", value=True)
    
    if st.button("New Session", type="primary", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.session_selected = "new"
        st.session_state.last_selected_session = "New Session"
        st.session_state.session_start_time = datetime.now()
        
    st.markdown("------------")
    st.subheader("Chat History")
    
    sessions = list_sessions(limit=20)
    if sessions:
        st.markdown("""
            <style>
            .chat-history-scroll {
                max-height: 300px;
                overflow-y: auto;
                padding-right: 5px;
            }
            .chat-button {
                text-align: left;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            </style>
            """, unsafe_allow_html=True)
        st.markdown('<div class="chat-history-scroll">', unsafe_allow_html=True)
        
        for session in sessions:
            messages = list(load_messages(session_id=session["session_id"]))
            if messages:
                first_message = next((message for message in messages if message["role"] == "user"), messages[0])
                display = first_message["content"][:30] + ("..." if len(first_message["content"]) > 30 else "")
            else:
                display = f"Chat {session['last_update'].strftime('%m/%d %H:%M')}"
                
            cols = st.columns([4, 1], gap="small")
            
            with cols[0]:
                if st.button(
                    display,
                    key=f"load_{session['session_id']}",
                    use_container_width=True,
                    help=f"Last updated: {session['last_update'].strftime('%Y-%m-%d %H:%M')}",
                ):
                    
                    st.session_state.session_id = session["session_id"]
                    st.session_state.messages = messages
                    st.session_state.session_selected = session["session_id"]
                    st.session_state.last_selected_session = display
                    st.session_state.session_start_time = datetime.now()
                    st.rerun()    
            
            with cols[1]:
                if st.button(
                    "delete",
                    key=f"delete_{session['session_id']}",
                    help="Delete chat"
                ):
                    delete_session(session_id=session["session_id"])
                    if st.session_state.session_id == session["session_id"]:
                        st.session_state.session_id = str(uuid.uuid4())
                        st.session_state.messages = []
                        st.session_state.session_selected = "new"
                        st.session_state.last_selected_session = "New Session"
                        st.session_state.session_start_time = datetime.now()
                    st.session_state.delete_triggered = True
                    st.rerun()
                    
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No chat history yet. Please start a conversation.")
        
    
    st.markdown("------------") 
    st.subheader("Search Settings")
    
    qtype = st.selectbox("Question type (filter)", ["All", "Information", "symptom", "treatment", "diagnosis"])
    qtype = None if qtype == "All" else qtype
    
    top_k = st.slider("Hybrid RRF candidates", 3, 20, value=config.DEFAULT_TOP_K)
    rerank_k = st.slider("Rerank top-k", 1, 10, value=config.DEFAULT_RERANK_K)
    llm_model = st.text_input("LLM model name", value=config.GROQ_MODEL_NAME)
    
      
    st.markdown("------------") 
    st.subheader("Qdrant Hybrid Search (bm25 + dense)")
    
    st.write(f"Average response time: {get_average_response_time():.2f} seconds")
    

# ============== Chat Display ==============

if st.session_state.delete_triggered and st.session_state.session_selected == "new":
        st.session_state.messages = []
        st.session_state.delete_triggered = False

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        

@track_request
def handle_user_query(user_query, qtype, top_k, rerank_k, llm_model):
    
    points = retriever.rrf_hybrid_search(
        query=user_query,
        qtype=qtype,
        limit=top_k,
    )
    payloads = retriever.get_payloads_from_points(
        points=points
    )
    reranked = reranker.rerank(
        query=user_query,
        candidates=payloads,
        top_k=rerank_k
    )
    contexts = [pair for pair, _ in reranked]
    prompt = utils.build_prompt(question=user_query, contexts=contexts)
    return groq_generate(prompt=prompt, model_name=llm_model)


if user_query := st.chat_input("Ask a medical question..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    if chat_memory_enabled:
        save_message(session_id=st.session.session_id, role="user", content=user_query)
        
    with st.chat_message("user"):
        st.markdown(user_query)
    with st.chat_message("assistant"):
        with st.snipper("Searching knowledge base..."):
            start = time.time()
            answer = handle_user_query(
                user_query=user_query,
                qtype=qtype,
                top_k=top_k,
                rerank_k=rerank_k,
                llm_model=llm_model
            )
            duration_time = time.time() - start
            
            st.markdown(answer)
            st.caption(f"Answer generated in {duration_time:.2f} seconds")
            
        st.session_state.messages.append({"role": "assistant", "content": answer})
        if chat_memory_enabled:
            save_message(
                session_id=st.session_state.session_id,
                role="assistant",
                content=answer
            )
        
        if len(st.session_state.messages) == 2:
            record_llm_model(llm_model)
            
        session_duration = (datetime.now() - st.session_state.session_start_time).total_seconds()
        if session_duration < 900:
            update_active_sessions(1)
        else:
            update_active_sessions(0)
            
            
        st.write("Was this message helpful?")
        col1, col2 = st.columns(2)
        if col1.button("YES", key=f"pos_{st.session_state.session_id}_{len(st.session_state.messages)}"):
            record_feedback(True)
            st.success("Feedback recorded. Thank you!")
        if col2.button("NO", key=f"neg_{st.session_state.session_id}_{len(st.session_state.messages)}"):
            record_feedback(False)
            st.warning("Feedback recorded. Thank you!")
            
    
# ============== Sidebar Syatem Status ============
            
st.sidebar.markdown()
st.markdown("------------") 
st.subheader("System Status")

try:
    qdrant_client = retriever.get_qdrant_client()
    st.sidebar.write("Qdrant connected:", bool(qdrant_client))
except Exception as e:
    st.sidebar.error(f"Qdrant error: {e}")
    
st.sidebar.write("Embedding model:", config.EMBEDDING_MODEL_NAME)
st.sidebar.write("Reranker model:", config.RERANKER_MODEL)
st.sidebar.write("Groq configured:", bool(config.GROQ_API_KEY))
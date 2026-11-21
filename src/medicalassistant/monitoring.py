import time
import threading
from prometheus_client import Counter, Gauge, Histogram, start_http_server, REGISTRY



_metrics_initialized = False
_server_started = False
_metrics_lock = threading.Lock()
_server_lock = threading.Lock()
_response_lock = threading.Lock()
_response_data = {
    'total_time': 0.0,
    'total_requests': 0
}

REQUEST_COUNT = None
RESPONSE_TIME = None
USER_FEEDBACK = None
ACTIVE_SESSIONS = None
LLM_MODEL_USED = None


def _initialize_metrics():
    
    global _metrics_initialized, REQUEST_COUNT, RESPONSE_TIME, USER_FEEDBACK, ACTIVE_SESSIONS, LLM_MODEL_USED
    
    with _metrics_lock:
        if not _metrics_initialized:
            try:
                for metric_name in [
                    'rag_requests_total', 'rag_response_time_seconds', 
                    'rag_user_feedback_total', 'rag_active_sessions', 
                    'rag_llm_model_used_total'
                ]:
                    if metric_name in REGISTRY._names_to_collectors:
                        REGISTRY.unregister(REGISTRY._names_to_collectors[metric_name])
                    
                REQUEST_COUNT = Counter(
                    "rag_requests_total",
                    "total number of queries processed by RAG system"
                )
                
                RESPONSE_TIME = Histogram(
                    "rag_response_time_seconds",
                    "response time for RAG responses in seconds",
                    buckets = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
                )
                
                USER_FEEDBACK = Counter(
                    "rag_user_feedback_total",
                    "user feedback counts",
                    ["feedback_type"]
                )
                
                ACTIVE_SESSIONS = Gauge(
                    "rag_active_sessions",
                    "number of currently active chat sessions"
                )
                
                LLM_MODEL_USED = Counter(
                    "rag_llm_model_used_total",
                    "number of queries served per LLm model",
                    ["model_name"]
                )
                _metrics_initialized = True
                print("Prometheus merics initialized successfully.")
                
            except Exception as e:
               print(f"error initializing prometheus metrics: {e}")
               
 
def start_monitoring_server(port=8000):
    
    global _server_started
    
    _initialize_metrics()
    with _server_lock:
        if not _server_started:
            try:
                start_http_server(addr="0.0.0.0", port=port)
                _server_started = True
                print(f"prometheus server started at port: {port}")
            except Exception as e:
                print(f"error starting prometheus server: {e}")
                

def track_request(func):
    
    def wrapper(*args, **kwargs):
        
        _initialize_metrics()
        
        if REQUEST_COUNT:
            REQUEST_COUNT.inc()
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            duration = time.time() - start_time
            
            if RESPONSE_TIME:
                RESPONSE_TIME.observe(duration)
            
            with _response_lock:
                _response_data["total_requests"] += 1
                _response_data["total_time"] += duration
            
    return wrapper


def record_feedback(is_positive: bool):
    
    _initialize_metrics()
    try:
        if USER_FEEDBACK:
            type = "positive" if is_positive else "negative"
            USER_FEEDBACK.labels(feedback_type=type).inc()
            print(f"user feedback recorded: {type}")
    except Exception as e:
        print(f"error recording feedback: {e}")
        

def update_active_sessions(count: int):
    
    _initialize_metrics()
    try:
        if ACTIVE_SESSIONS:
            ACTIVE_SESSIONS.set(count)
            print(f"active sessions updated: {count}")
    except Exception as e:
        print(f"error updating active sessions: {e}")
        
        
def record_llm_model(model_name: str):
    
    _initialize_metrics()
    try:
        if LLM_MODEL_USED and model_name and model_name.strip():
            LLM_MODEL_USED.labels(model_name=model_name).inc()
            print(f"used LLM model recorded: {model_name}")
    except Exception as e:
        print(f"error recording LLM model: {e}")
        

def get_average_response_time():
    
    with _response_lock:
        if _response_data['total_requests'] == 0:
            return 0.0
        return _response_data["total_time"] / _response_data["total_requests"]
    
    
def get_metrics_summary():
    
    active_sessions_value = 0
    if ACTIVE_SESSIONS and hasattr(ACTIVE_SESSIONS, "_value"):
        active_sessions_value = ACTIVE_SESSIONS._value.get()
        
    return {
        "total_requests": _response_data["total_requests"],
        "average_response_llm": get_average_response_time(),
        "active_sessions": active_sessions_value
    }
                  
# Medical RAG Assistant

Implementation of a question-answering medical assistant using different retrieval and hybrid search techniques:<br/>
    
* Hybrid Retrieval Augmented Generation (RAG)
* Feedback tracking
* Realtime Monitoring
    * Active sessions
    * User feedback count
    * Total queries
    * Response time
* Chat Memory to save past sessions
    
## Technology Stack

| Component  | Technology |
| ------------- | ------------- |
| Dataset  |  [Comprehensive Medical Q&A Dataset](https://www.kaggle.com/datasets/thedevastator/comprehensive-medical-q-a-dataset)  |
| Embeddings  | SentenceTransformers  |
| Vector Store  | Qdrant  |
| Search Engine  | VectorSearch, MinSearch, ElasticSearch  |
| LLM  | Groq  |
| Reranker  | CrossEncoder (SentenceTransformer)  |
| Evaluation  | Hit@K, MRR  |
| Metrics and Monitoring  | Prometheus, Grafana  |
| UI  | Streamlit  |


## Metrics

| Metric  | Description |
| ------------- | ------------- |
| rag_request_count_total  | total number of processed queries  |
| rag_active_sessions  | Number of active chat sessions  |
| rag_response_time_seconds  | Response time per request (Histogram)  |
| rag_user_feedback_total  | Number of Positive/Negative feedbacks  |


## Setup

### Prerequisites
- Groq API Key
- Docker and Docker Compose


### Installation

Create Conda environment, install requirements, formet code:
```
make setup
make format
```

### Start Services

Start services using Docker Compose:

```
docker-compose up
```

| Service  | Port | Dashboard |
| ------------- | ------------- | ------------- |
| PostgreSQL   | 5432  | [http://localhost:5432/](http://localhost:5432/)
| Prometheus   | 9090  | [http://localhost:9090/targets/](http://localhost:9090/targets/)
| Grafana   | 3000  | [http://localhost:3000/](http://localhost:3000/)
| Qdrant   | 6333  | [http://localhost:6333/](http://localhost:6333/)



### Run App

Run Streamlit app:

```
streamlit run main.py --server.address=0.0.0.0
```
 Now, you can access your app using: [http://localhost:8501](http://localhost:8501) 


# Low-Level Design — Personalized E-Commerce Recommendation Platform
**Day 7 Deliverable — PS-027 LLD Level**

## 1. System Architecture Overview

```
                     ┌─────────────────┐
                     │   Client Apps    │
                     │ (Web / Mobile)   │
                     └────────┬─────────┘
                              │ REST/HTTPS
                     ┌────────▼─────────┐
                     │   API Gateway     │
                     └────────┬─────────┘
          ┌───────────────────┼────────────────────┐
          ▼                   ▼                    ▼
┌──────────────────┐ ┌─────────────────┐  ┌────────────────────┐
│ Recommendation    │ │ Purchase-Intent  │  │ Product Search /   │
│ Service (CF + CB) │ │ Prediction Svc   │  │ Discovery Service   │
└─────────┬─────────┘ └────────┬─────────┘  └──────────┬─────────┘
          │                    │                        │
          ▼                    ▼                        ▼
┌──────────────────────────────────────────────────────────────┐
│                    Feature Store / Cache (Redis)               │
└───────────────────────────┬────────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│         Data Layer: User Profile DB | Product Catalog DB       │
│         Transaction Log DB | Vector DB (embeddings)             │
└──────────────────────────────────────────────────────────────┘
```

## 2. Component Design Specifications

### 2.1 Recommendation Service
- Serves content-based and collaborative filtering recommendations (Day 1–2 models) and, in later
  phases, DL-based (Transformer/VAE) recommendations.
- Stateless service; reads precomputed similarity matrices / embeddings from the Feature Store.
- Horizontal scaling via container replicas behind the API Gateway.

### 2.2 Purchase-Intent Prediction Service
- Wraps the tuned ensemble model (Day 2) behind a FastAPI endpoint (`/predict`).
- Model artifacts versioned and hot-swappable without downtime (blue/green deployment).

### 2.3 Product Search / Discovery Service
- Combines structured filters (category, price range) with vector similarity search
  (RAG-based semantic search, Day 8) over product descriptions and reviews.

## 3. API Contracts

### `POST /recommendations/content-based`
```json
Request:  { "product_id": "1133", "top_n": 5 }
Response: { "recommendations": [ { "product_id": "...", "score": 0.91 }, ... ] }
```

### `POST /recommendations/collaborative`
```json
Request:  { "customer_id": "CUST_00042", "top_n": 5 }
Response: { "recommendations": [ { "product_id": "...", "score": 0.87 }, ... ] }
```

### `POST /predict/purchase-intent`
```json
Request:  { "price": 1499.0, "quantity": 1, "category": "Electronics", "day_of_week": 4, "month": 6 }
Response: { "purchase_probability": 0.73, "prediction": 1 }
```

### `POST /assistant/query` (Day 8 RAG / Day 9 Agent)
```json
Request:  { "customer_id": "CUST_00042", "query": "Do you have a good budget laptop bag?" }
Response: { "answer": "...", "sources": [ "product_id: 1042", "review_id: R00312" ] }
```

## 4. Data Models / Schemas

**customers**: `customer_id (PK), age, gender, city, signup_date`
**products**: `product_id (PK), product_name, category, sub_category, price, avg_rating, brand`
**transactions**: `transaction_id (PK), customer_id (FK), product_id (FK), price, quantity, purchase_date, rating, purchased`
**customer_features** (derived): `customer_id (PK), recency_days, frequency, monetary, avg_order_value, segment`
**reviews**: `review_id (PK), product_id (FK), review_text, sentiment`
**embeddings** (vector DB): `id (PK), source_type (product|review), vector(float[]), metadata (JSON)`

## 5. Non-Functional Requirements

| Requirement | Approach |
|---|---|
| Scalability | Stateless services behind load balancer; horizontal autoscaling on request queue depth |
| Latency | Feature Store (Redis) caching for hot user/product features; target p95 < 200ms for recommendation endpoints |
| Security | OAuth2/JWT on API Gateway; PII (customer data) encrypted at rest; role-based access to admin endpoints |
| Observability | Structured logging + request tracing (OpenTelemetry); model-drift monitoring dashboards |
| Availability | Multi-AZ deployment; graceful degradation to content-based recs if collaborative service is down |

## 6. Deployment Strategy
- Containerized services (Docker) orchestrated via Kubernetes.
- CI/CD: model retraining pipeline triggers on new transaction batch → validation → canary deploy → full rollout.
- Vector DB (FAISS/Chroma/Pinecone) and Ollama-served SLM run as separate pods with GPU/CPU node affinity respectively.

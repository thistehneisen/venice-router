# Venice Router - Production Deployment Plan

## Executive Summary

The Venice Unified Router (v3) is a **lightweight, CPU-only routing service**. It uses heuristic-based classifiers (string matching, regex patterns, rule-based logic) to route requests to appropriate AI models. 

**GPU Requirements: None.**

This service performs zero ML inference - it only decides *which* model should handle a request, it doesn't run the models themselves.

### Resource Analysis

| Component | Implementation | Compute Type |
|-----------|----------------|--------------|
| TaskClassifier | Keyword matching, regex | CPU only |
| ContentClassifier | Keyword sets, string search | CPU only |
| ComplexityClassifier | Length-based scoring, keyword detection | CPU only |
| RoleplayClassifier | Regex patterns, keyword sets | CPU only |
| ModelSelector | Rule-based mapping | CPU only |

**Estimated Resource Requirements:**
- CPU: 0.25-0.5 vCPU per instance (scales with traffic)
- Memory: 128-256 MB per instance
- Disk: < 100 MB (code + dependencies)
- Network: Low bandwidth (JSON payloads only)

---

## Recommended Deployment: GCP Cloud Run

Cloud Run is the ideal choice for this workload:

### Why Cloud Run?

1. **Scale to zero** - Pay nothing when there's no traffic
2. **Auto-scaling** - Handles traffic spikes automatically
3. **No infrastructure management** - Fully managed
4. **Cost effective** - ~$0.00002400/vCPU-second, ~$0.00000250/GiB-second
5. **Fast cold starts** - Python + FastAPI starts in < 1 second

### Deployment Configuration

```yaml
# service.yaml - Cloud Run service configuration
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: venice-router
  labels:
    app: venice-router
spec:
  template:
    metadata:
      annotations:
        autoscaling.knative.dev/minScale: "1"      # Keep 1 instance warm
        autoscaling.knative.dev/maxScale: "100"    # Max concurrent instances
        run.googleapis.com/cpu-throttling: "false" # Always-on CPU
    spec:
      containerConcurrency: 80  # Requests per container
      timeoutSeconds: 30
      containers:
        - image: gcr.io/${PROJECT_ID}/venice-router:latest
          ports:
            - containerPort: 8080
          resources:
            limits:
              cpu: "1"
              memory: "512Mi"
          env:
            - name: PORT
              value: "8080"
          startupProbe:
            httpGet:
              path: /v1/health
              port: 8080
            initialDelaySeconds: 0
            periodSeconds: 1
            failureThreshold: 10
          livenessProbe:
            httpGet:
              path: /v1/health
              port: 8080
            periodSeconds: 10
```

### Dockerfile

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY venice_router/ ./venice_router/

# Run with uvicorn
ENV PORT=8080
EXPOSE 8080

CMD ["uvicorn", "venice_router.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
```

### Deployment Commands

```bash
# Build and push container
gcloud builds submit --tag gcr.io/${PROJECT_ID}/venice-router

# Deploy to Cloud Run
gcloud run deploy venice-router \
  --image gcr.io/${PROJECT_ID}/venice-router:latest \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu 1 \
  --memory 512Mi \
  --min-instances 1 \
  --max-instances 100 \
  --concurrency 80 \
  --timeout 30
```

### Estimated Costs (Cloud Run)

| Traffic Level | Monthly Cost (est.) |
|--------------|---------------------|
| 1M requests/month | ~$5-15 |
| 10M requests/month | ~$30-80 |
| 100M requests/month | ~$200-500 |

---

## Alternative: GKE with CPU Nodes

If you need more control or are already running GKE:

### Node Pool Configuration

```yaml
# Use cost-effective e2 machine types
apiVersion: container.google.cloud.platform.cnrm.cloud.google.com/v1beta1
kind: ContainerNodePool
metadata:
  name: venice-router-pool
spec:
  location: us-central1
  nodeConfig:
    machineType: e2-small  # 2 vCPU, 2 GB RAM - plenty for this workload
    diskSizeGb: 20
    diskType: pd-standard
```

### Kubernetes Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: venice-router
  labels:
    app: venice-router
spec:
  replicas: 2
  selector:
    matchLabels:
      app: venice-router
  template:
    metadata:
      labels:
        app: venice-router
    spec:
      containers:
        - name: venice-router
          image: gcr.io/${PROJECT_ID}/venice-router:latest
          ports:
            - containerPort: 8080
          resources:
            requests:
              cpu: "100m"
              memory: "128Mi"
            limits:
              cpu: "500m"
              memory: "256Mi"
          livenessProbe:
            httpGet:
              path: /v1/health
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 10
          readinessProbe:
            httpGet:
              path: /v1/health
              port: 8080
            initialDelaySeconds: 3
            periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: venice-router
spec:
  selector:
    app: venice-router
  ports:
    - port: 80
      targetPort: 8080
  type: ClusterIP
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: venice-router-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: venice-router
  minReplicas: 2
  maxReplicas: 20
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
```

---

## NOT Recommended: H100 Fleet

### Why H100s Are Wrong for This Workload

| Factor | H100 | What This Service Needs |
|--------|------|-------------------------|
| Cost | ~$2-3/hour (~$1,500-2,200/month) | ~$5-50/month |
| Compute Type | Tensor cores, 80GB HBM3 | Simple CPU string ops |
| Use Case | LLM inference, training | Request routing |
| Efficiency | 0.001% utilization | Would waste 99.999% of capacity |

**Using H100s for this service is like:**
- Using a supercomputer to run a calculator app
- Renting a Boeing 747 to deliver a letter
- Buying a Lamborghini to drive to the mailbox

### When H100s Make Sense

H100s should be reserved for:
- Running the actual LLM models (Mistral, Qwen, etc.)
- Image generation models (Stable Diffusion, etc.)
- Video generation models (Runway, Kling, etc.)
- Model fine-tuning and training

The Venice Router *routes to* these models - it doesn't run them.

---

## Production Checklist

### Security
- [ ] Enable Cloud Run authentication (or put behind API gateway)
- [ ] Set up VPC connector for internal service communication
- [ ] Configure IAM roles (principle of least privilege)
- [ ] Enable Cloud Armor for DDoS protection (if public-facing)

### Observability
- [ ] Enable Cloud Logging (automatic with Cloud Run)
- [ ] Set up Cloud Monitoring dashboards
- [ ] Configure alerting on error rates and latency
- [ ] Implement structured logging in the application

### Reliability
- [ ] Deploy to multiple regions for geo-redundancy
- [ ] Set up Cloud Load Balancing for multi-region
- [ ] Configure health checks and auto-healing
- [ ] Implement circuit breakers for downstream dependencies

### Performance
- [ ] Enable HTTP/2 for multiplexed connections
- [ ] Consider connection pooling if calling external services
- [ ] Monitor p50/p95/p99 latency metrics
- [ ] Set appropriate timeout values

---

## Environment Variables

```bash
# Required
PORT=8080

# Optional - for future enhancements
LOG_LEVEL=INFO
ENABLE_METRICS=true
```

---

## CI/CD Pipeline (GitHub Actions)

```yaml
# .github/workflows/deploy.yaml
name: Deploy to Cloud Run

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v2
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      
      - name: Set up Cloud SDK
        uses: google-github-actions/setup-gcloud@v2
      
      - name: Build and Push
        run: |
          gcloud builds submit --tag gcr.io/${{ vars.GCP_PROJECT }}/venice-router
      
      - name: Deploy to Cloud Run
        run: |
          gcloud run deploy venice-router \
            --image gcr.io/${{ vars.GCP_PROJECT }}/venice-router:latest \
            --platform managed \
            --region us-central1 \
            --cpu 1 \
            --memory 512Mi \
            --min-instances 1 \
            --max-instances 100
```

---

## Summary

| Option | Monthly Cost | Complexity | Recommendation |
|--------|-------------|------------|----------------|
| **Cloud Run** | $5-500 | Low | **Best choice** |
| GKE (CPU nodes) | $50-200 | Medium | Good if already on GKE |
| Compute Engine | $20-100 | Medium | Viable for fixed capacity |
| H100 Fleet | $1,500-2,200 | High | **Do not use** |

**Bottom line:** Deploy to Cloud Run. It's the simplest, cheapest, and most appropriate solution for a lightweight Python routing service.

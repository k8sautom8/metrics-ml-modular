# Realtime Forecasting & Web Interface Implementation Assessment

**Date**: 2025-01-05  
**Purpose**: Comprehensive assessment of implementing realtime forecasting and live web graphs

---

## 📋 Executive Summary

**Current State**: The system is a batch-oriented CLI tool that:
- Fetches historical data from Prometheus/VictoriaMetrics
- Loads pre-trained models from disk
- Generates forecasts on-demand
- Outputs results to console and PNG plots

**Goal**: Enable realtime forecasting with live web graphs

**Estimated Effort**: 
- **Realtime Forecasting**: 2-3 weeks (medium complexity)
- **Web Interface**: 3-4 weeks (medium-high complexity)
- **Total**: 5-7 weeks for full implementation

---

## 🔍 Current Architecture Analysis

### How Forecasts Work Now

1. **Data Fetching** (`core/data_fetcher.py`):
   - Uses HTTP GET requests to VictoriaMetrics/Prometheus API
   - Fetches historical data (default: 720 hours / 30 days)
   - Supports chunking for large time ranges
   - Returns pandas DataFrames

2. **Model Loading** (`core/storage.py`):
   - Models stored as pickle files in `model_files/`
   - Manifests track which models exist for which entities
   - Models include: Prophet, ARIMA, LSTM, LightGBM ensembles

3. **Forecast Generation** (`cli/forecast_runner.py`):
   - Runs on-demand via CLI: `python metrics.py --forecast`
   - Loads cached models
   - Updates models with recent data (last 7 days for Prophet, 14 days for ARIMA)
   - Generates predictions for horizon (default: 15 minutes)
   - Saves plots as PNG files

4. **Output**:
   - Console output (text summaries)
   - PNG plot files in `forecast_plots/`
   - CSV dumps (optional)
   - Webhook alerts (optional)

### Key Components

| Component | Purpose | Current State |
|-----------|---------|---------------|
| `core/data_fetcher.py` | Fetch metrics from VM/Prometheus | ✅ Batch HTTP requests |
| `training/predictor.py` | Generate predictions from models | ✅ On-demand |
| `training/forecast_updater.py` | Update models with recent data | ✅ Last 7-14 days |
| `visualization/plot_generator.py` | Generate plots | ✅ PNG files only |
| `core/storage.py` | Model persistence | ✅ Pickle files |
| Web interface | None | ❌ Not implemented |
| Realtime streaming | None | ❌ Not implemented |
| REST API | None | ❌ Not implemented |

---

## 🎯 Realtime Forecasting Requirements

### What "Realtime" Means

**Option 1: Continuous Polling (Recommended)**
- Poll Prometheus/VictoriaMetrics every 15-60 seconds
- **Use cached models** (updated separately via cron, not every poll)
- Generate fresh predictions from cached models
- Cache recent predictions to avoid recomputation
- **Pros**: Simple, works with existing infrastructure, fast (no model training)
- **Cons**: Not truly "realtime" (15-60s latency)

**Key Insight**: Models don't need to be updated every poll! Most models (CPU/Memory/I/O) can be updated weekly. Only disk models might need daily updates. See `MODEL_UPDATE_STRATEGY_ANALYSIS.md` for details.

**Option 2: Streaming (Advanced)**
- Use Prometheus remote write or VictoriaMetrics streaming API
- Push-based updates instead of polling
- **Pros**: Lower latency, more efficient
- **Cons**: Requires infrastructure changes, more complex

### Implementation Plan for Realtime Forecasting

#### Phase 1: Continuous Polling Service (1-2 weeks)

**1.1 Create Realtime Service** (`realtime/forecast_service.py`)
```python
class RealtimeForecastService:
    def __init__(self, poll_interval=60):
        self.poll_interval = poll_interval
        self.cached_predictions = {}
        self.last_update = {}
    
    def start(self):
        """Start continuous polling loop"""
        while True:
            self.update_all_forecasts()
            time.sleep(self.poll_interval)
    
    def update_all_forecasts(self):
        """Fetch latest data and update forecasts"""
        # 1. Fetch latest metrics (last 1 hour only)
        # 2. Update models incrementally
        # 3. Generate new predictions
        # 4. Cache results
```

**1.2 Incremental Data Fetching** (`core/data_fetcher.py`)
- Add `fetch_realtime_metrics()` function
- Fetch only last 1-2 hours of data (not full history)
- Use smaller step size (1m instead of 5m)
- Cache last fetch timestamp to avoid duplicates

**1.3 Model Update Strategy** (`training/forecast_updater.py`)
- **Key Insight**: Don't update models every poll!
- Most models (CPU/Memory/I/O): Update weekly (patterns are stable)
- Disk models: Update daily or every 2-3 days (trends can change)
- Add timestamp tracking (`last_update`) to manifests
- Only update if `(now - last_update) > update_frequency_days`
- Separate `--update-models` command (run via cron)
- Realtime service just uses cached models (fast!)

**1.4 Prediction Caching** (`realtime/cache.py`)
- Cache predictions for 1-5 minutes
- Invalidate when new data arrives
- Store in memory (Redis optional for multi-instance)

**Work Estimate**: 1-2 weeks
- Service architecture: 2-3 days
- Incremental fetching: 1-2 days
- Model optimization: 2-3 days
- Testing & integration: 2-3 days

#### Phase 2: Performance Optimization (1 week)

**2.1 Async Data Fetching**
- Use `asyncio` and `aiohttp` for concurrent requests
- Fetch multiple metrics in parallel
- Reduce total fetch time from ~10s to ~2s

**2.2 Model Update Optimization**
- Skip model updates if data hasn't changed significantly
- Use rolling window updates (only last N points)
- Parallelize model updates for multiple entities

**2.3 Memory Management**
- Limit cached predictions to last 1 hour
- Garbage collect old model states
- Monitor memory usage

**Work Estimate**: 1 week
- Async implementation: 2-3 days
- Optimization: 2-3 days
- Testing: 1-2 days

---

## 🌐 Web Interface Requirements

### Architecture Options

**Option 1: Simple Flask/FastAPI + Plotly (Recommended)**
- Backend: FastAPI (async, modern, fast)
- Frontend: HTML + JavaScript + Plotly.js
- Updates: Server-Sent Events (SSE) or WebSocket
- **Pros**: Simple, Plotly handles live updates well
- **Cons**: Less modern UI framework

**Option 2: FastAPI + React + Plotly**
- Backend: FastAPI REST API
- Frontend: React SPA with Plotly.js
- Updates: WebSocket or polling
- **Pros**: Modern, scalable, better UX
- **Cons**: More complex, requires build step

**Option 3: FastAPI + Streamlit**
- Backend: FastAPI
- Frontend: Streamlit (Python-based)
- Updates: Auto-refresh
- **Pros**: Very fast to build, Python-only
- **Cons**: Less customizable, performance limits

### Recommended: Option 1 (FastAPI + Plotly.js)

#### Implementation Plan for Web Interface

#### Phase 1: REST API (1 week)

**1.1 Create API Server** (`api/server.py`)
```python
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

app = FastAPI()

@app.get("/api/forecasts")
async def get_forecasts(entity: str = None):
    """Get latest forecasts for all or specific entity"""
    return realtime_service.get_cached_predictions(entity)

@app.get("/api/metrics/history")
async def get_metric_history(entity: str, metric: str, hours: int = 24):
    """Get historical metric data"""
    return fetch_metric_history(entity, metric, hours)

@app.get("/api/entities")
async def get_entities():
    """List all monitored entities"""
    return list_entities()

@app.websocket("/ws/forecasts")
async def websocket_forecasts(websocket: WebSocket):
    """WebSocket for live forecast updates"""
    await websocket.accept()
    while True:
        forecasts = realtime_service.get_cached_predictions()
        await websocket.send_json(forecasts)
        await asyncio.sleep(5)  # Update every 5 seconds
```

**1.2 Data Serialization** (`api/serializers.py`)
- Convert pandas DataFrames to JSON
- Format timestamps as ISO strings
- Include metadata (entity, metric type, confidence)

**1.3 Integration with Realtime Service**
- Connect API to `RealtimeForecastService`
- Expose cached predictions via REST endpoints
- Stream updates via WebSocket/SSE

**Work Estimate**: 1 week
- API endpoints: 2-3 days
- Serialization: 1 day
- Integration: 1-2 days
- Testing: 1 day

#### Phase 2: Frontend (1-2 weeks)

**2.1 HTML Dashboard** (`api/static/index.html`)
```html
<!DOCTYPE html>
<html>
<head>
    <title>Metrics AI Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</head>
<body>
    <div id="dashboard">
        <h1>Realtime Forecasts</h1>
        <div id="entity-selector"></div>
        <div id="forecast-plots"></div>
    </div>
    <script src="/static/dashboard.js"></script>
</body>
</html>
```

**2.2 JavaScript Client** (`api/static/dashboard.js`)
```javascript
// Connect to WebSocket
const ws = new WebSocket('ws://localhost:8000/ws/forecasts');

// Update plots when data arrives
ws.onmessage = (event) => {
    const forecasts = JSON.parse(event.data);
    updatePlots(forecasts);
};

function updatePlots(forecasts) {
    // Use Plotly.js to create/update time series plots
    Plotly.newPlot('forecast-plots', {
        data: forecasts.map(f => ({
            x: f.timestamps,
            y: f.values,
            name: f.entity,
            type: 'scatter',
            mode: 'lines'
        })),
        layout: { title: 'Realtime Forecasts' }
    });
}
```

**2.3 Plotly.js Integration**
- Convert forecast data to Plotly format
- Support multiple entities on same plot
- Add confidence intervals (shaded regions)
- Auto-update every 5-10 seconds

**Work Estimate**: 1-2 weeks
- HTML/CSS layout: 2-3 days
- JavaScript logic: 3-4 days
- Plotly integration: 2-3 days
- Testing & polish: 2-3 days

#### Phase 3: Advanced Features (1 week)

**3.1 Entity Filtering**
- Dropdown to select entity
- Multi-select for comparing entities
- Search/filter functionality

**3.2 Metric Selection**
- Toggle between CPU, Memory, Disk, I/O
- Multiple metrics on same plot
- Metric-specific thresholds

**3.3 Historical View**
- Time range selector (last hour, day, week)
- Zoom/pan on plots
- Export to CSV/PNG

**3.4 Alerts Display**
- Show active alerts
- Alert history
- Alert severity indicators

**Work Estimate**: 1 week
- Filtering: 2 days
- Historical view: 2 days
- Alerts: 1 day
- Testing: 1 day

---

## 📊 Detailed Work Breakdown

### Realtime Forecasting

| Task | Complexity | Effort | Dependencies |
|------|------------|--------|--------------|
| Create `RealtimeForecastService` | Medium | 3 days | None |
| Incremental data fetching | Low | 2 days | Service |
| Optimize model updates | Medium | 3 days | Service |
| Prediction caching | Low | 2 days | Service |
| Async/parallel fetching | Medium | 3 days | Incremental fetching |
| Performance testing | Low | 2 days | All above |
| **Total** | | **15 days (3 weeks)** | |

### Web Interface

| Task | Complexity | Effort | Dependencies |
|------|------------|--------|--------------|
| FastAPI server setup | Low | 1 day | None |
| REST API endpoints | Medium | 3 days | Server |
| WebSocket/SSE streaming | Medium | 2 days | API |
| Data serialization | Low | 1 day | API |
| HTML/CSS dashboard | Low | 2 days | None |
| JavaScript client | Medium | 4 days | Dashboard |
| Plotly.js integration | Medium | 3 days | JavaScript |
| Entity filtering | Low | 2 days | Dashboard |
| Historical view | Medium | 2 days | Dashboard |
| Alerts display | Low | 1 day | Dashboard |
| Testing & polish | Low | 2 days | All above |
| **Total** | | **23 days (4.5 weeks)** | |

### Total Estimated Effort

- **Realtime Forecasting**: 3 weeks
- **Web Interface**: 4.5 weeks
- **Overlap/Integration**: 1 week saved (can work in parallel)
- **Total**: **6-7 weeks** for full implementation

---

## 🛠️ Technical Implementation Details

### 1. Realtime Service Architecture

```python
# realtime/forecast_service.py
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd

class RealtimeForecastService:
    def __init__(
        self,
        poll_interval: int = 60,  # seconds
        cache_ttl: int = 300,  # 5 minutes
        update_window_hours: int = 1  # Only fetch last 1 hour
    ):
        self.poll_interval = poll_interval
        self.cache_ttl = cache_ttl
        self.update_window_hours = update_window_hours
        self.cached_predictions: Dict[str, Dict] = {}
        self.last_update: Dict[str, datetime] = {}
        self.running = False
    
    async def start(self):
        """Start the realtime service"""
        self.running = True
        while self.running:
            await self.update_all_forecasts()
            await asyncio.sleep(self.poll_interval)
    
    async def update_all_forecasts(self):
        """Fetch latest data and update all forecasts"""
        # 1. Get list of entities from manifests
        entities = self._get_monitored_entities()
        
        # 2. Fetch latest metrics (parallel)
        tasks = [self._update_entity_forecast(entity) for entity in entities]
        await asyncio.gather(*tasks)
    
    async def _update_entity_forecast(self, entity: str):
        """Update forecast for a single entity"""
        try:
            # Fetch latest data (last 1 hour)
            data = await self._fetch_realtime_data(entity)
            
            # Check if prediction cache is still valid
            if self._is_cache_valid(entity):
                return
            
            # Load cached model (don't update model here - that's done separately)
            model = await self._load_cached_model(entity)
            
            # Check if model needs update (based on last_update timestamp)
            if self._should_update_model(entity, model):
                # Model is stale - update it (but this is rare - weekly for most models)
                model = await self._update_model(entity, data)
            
            # Generate new prediction from model (this is fast - just prediction)
            forecast = await self._generate_forecast(entity, model, data)
            
            # Cache result
            self.cached_predictions[entity] = forecast
            self.last_update[entity] = datetime.now()
            
        except Exception as e:
            print(f"Error updating forecast for {entity}: {e}")
    
    def get_cached_predictions(self, entity: Optional[str] = None) -> Dict:
        """Get cached predictions (for API)"""
        if entity:
            return self.cached_predictions.get(entity, {})
        return self.cached_predictions
    
    def _is_cache_valid(self, entity: str) -> bool:
        """Check if cached prediction is still valid"""
        if entity not in self.last_update:
            return False
        age = (datetime.now() - self.last_update[entity]).total_seconds()
        return age < self.cache_ttl
```

### 2. API Server Structure

```python
# api/server.py
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import asyncio
from realtime.forecast_service import RealtimeForecastService

app = FastAPI()
realtime_service = RealtimeForecastService(poll_interval=60)

# Serve static files (HTML, JS, CSS)
app.mount("/static", StaticFiles(directory="api/static"), name="static")

@app.on_event("startup")
async def startup():
    """Start realtime service on startup"""
    asyncio.create_task(realtime_service.start())

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve dashboard HTML"""
    with open("api/static/index.html") as f:
        return f.read()

@app.get("/api/forecasts")
async def get_forecasts(entity: str = None):
    """Get latest forecasts"""
    return realtime_service.get_cached_predictions(entity)

@app.get("/api/metrics/history")
async def get_metric_history(entity: str, metric: str, hours: int = 24):
    """Get historical metric data"""
    from core.data_fetcher import fetch_and_preprocess_data
    # Implementation here
    pass

@app.websocket("/ws/forecasts")
async def websocket_forecasts(websocket: WebSocket):
    """WebSocket for live updates"""
    await websocket.accept()
    try:
        while True:
            forecasts = realtime_service.get_cached_predictions()
            await websocket.send_json(forecasts)
            await asyncio.sleep(5)  # Update every 5 seconds
    except WebSocketDisconnect:
        pass
```

### 3. Data Flow

```
┌─────────────────┐
│ Prometheus/VM   │
│   (Metrics)     │
└────────┬────────┘
         │ HTTP GET (every 60s)
         ▼
┌─────────────────┐
│ RealtimeService │
│  - Fetch data   │
│  - Update models│
│  - Generate     │
│    forecasts    │
│  - Cache results│
└────────┬────────┘
         │
         ├──► REST API ──► Frontend (polling)
         │
         └──► WebSocket ──► Frontend (push)
```

---

## 🔧 Dependencies & Infrastructure

### New Python Packages Required

```txt
# For web server
fastapi>=0.100.0
uvicorn[standard]>=0.23.0
websockets>=11.0

# For async HTTP requests
aiohttp>=3.8.0

# For optional Redis caching
redis>=4.5.0
hiredis>=2.2.0

# For frontend (if using React)
# npm packages: react, plotly.js, axios
```

### Infrastructure Requirements

1. **Server Resources**:
   - CPU: 2-4 cores (for parallel processing)
   - RAM: 4-8 GB (for model caching)
   - Disk: 1-2 GB (for model files)

2. **Network**:
   - Access to Prometheus/VictoriaMetrics API
   - Port 8000 (or configurable) for web server

3. **Optional**:
   - Redis (for distributed caching if multiple instances)
   - Nginx (for reverse proxy/load balancing)

---

## 📈 Performance Considerations

### Current Performance (Batch Mode)

- **Data Fetching**: ~10-30 seconds (for 30 days of data)
- **Model Update**: ~5-15 seconds per entity (Prophet refit)
- **Prediction**: ~1-2 seconds per entity
- **Total per Run**: ~1-5 minutes (depending on # entities)

### Target Performance (Realtime Mode)

- **Data Fetching**: ~1-2 seconds (for 1 hour of data)
- **Model Update**: ~1-3 seconds per entity (incremental)
- **Prediction**: ~0.5-1 second per entity
- **Total per Update**: ~5-10 seconds (for 10 entities)
- **Update Frequency**: Every 60 seconds

### Optimization Strategies

1. **Parallel Processing**: Update multiple entities concurrently
2. **Selective Updates**: Only update entities with new data
3. **Caching**: Cache predictions for 5 minutes
4. **Incremental Updates**: Only refit on last 1 hour, not full history
5. **Async I/O**: Use async/await for non-blocking operations

---

## 🚀 Deployment Options

### Option 1: Standalone Service

```bash
# Run realtime service + API server
python -m api.server
# Or with uvicorn
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### Option 2: Docker Container

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Option 3: Systemd Service

```ini
[Unit]
Description=Metrics AI Realtime Service
After=network.target

[Service]
Type=simple
User=metrics-ai
WorkingDirectory=/opt/metrics-ai
ExecStart=/usr/bin/python3 -m api.server
Restart=always

[Install]
WantedBy=multi-user.target
```

---

## ✅ Testing Strategy

### Unit Tests

- Test `RealtimeForecastService` with mock data
- Test API endpoints with test client
- Test data serialization/deserialization

### Integration Tests

- Test full flow: fetch → update → predict → cache
- Test WebSocket connection and updates
- Test API with real Prometheus data

### Performance Tests

- Measure update latency
- Measure memory usage over time
- Test with 10, 50, 100 entities

### Load Tests

- Test API with concurrent requests
- Test WebSocket with multiple clients
- Test under high update frequency

---

## 📝 Migration Path

### Phase 1: Add Realtime Service (Week 1-3)
1. Create `realtime/` module
2. Implement `RealtimeForecastService`
3. Add incremental data fetching
4. Test with existing models

### Phase 2: Add API Server (Week 4-5)
1. Create `api/` module
2. Implement REST endpoints
3. Add WebSocket support
4. Test API with realtime service

### Phase 3: Add Frontend (Week 6-7)
1. Create HTML dashboard
2. Implement JavaScript client
3. Integrate Plotly.js
4. Test end-to-end

### Phase 4: Polish & Deploy (Week 8)
1. Add error handling
2. Add monitoring/logging
3. Performance optimization
4. Documentation

---

## 🎯 Success Criteria

### Realtime Forecasting
- ✅ Updates forecasts every 60 seconds
- ✅ Latency < 10 seconds per update cycle
- ✅ Supports 10+ entities concurrently
- ✅ Memory usage < 8 GB

### Web Interface
- ✅ Dashboard loads in < 2 seconds
- ✅ Plots update every 5-10 seconds
- ✅ Supports 10+ concurrent users
- ✅ Responsive design (mobile-friendly)

---

## 🔮 Future Enhancements

### Short-term (Post-MVP)
- Alert notifications in UI
- Historical forecast comparison
- Export forecasts to CSV/JSON
- User authentication

### Medium-term
- Multi-tenant support
- Custom dashboard layouts
- Metric correlation analysis
- Anomaly detection visualization

### Long-term
- Machine learning model versioning
- A/B testing for models
- Automated model retraining
- Integration with Grafana/Prometheus UI

---

## 📚 References

### Current Codebase
- `cli/forecast_runner.py`: Forecast mode implementation
- `core/data_fetcher.py`: Data fetching logic
- `training/predictor.py`: Prediction generation
- `training/forecast_updater.py`: Model updates
- `visualization/plot_generator.py`: Plot generation

### External Resources
- FastAPI: https://fastapi.tiangolo.com/
- Plotly.js: https://plotly.com/javascript/
- WebSocket: https://developer.mozilla.org/en-US/docs/Web/API/WebSocket
- Prometheus API: https://prometheus.io/docs/prometheus/latest/querying/api/

---

**End of Assessment Document**


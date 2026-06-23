import time
from typing import Dict, Any, List
from collections import defaultdict

class MetricsTracker:
    def __init__(self):
        # Latency histories
        self.latencies = defaultdict(list)
        # Call counters
        self.counters = defaultdict(int)
        
    def record_latency(self, name: str, duration_sec: float):
        """Records a latency measurement for a given category."""
        self.latencies[name].append(duration_sec)
        # Keep only the last 100 measurements to avoid memory growth
        if len(self.latencies[name]) > 100:
            self.latencies[name].pop(0)
            
    def increment_counter(self, name: str):
        """Increments call count for an event/endpoint."""
        self.counters[name] += 1
        
    def get_summary(self) -> Dict[str, Any]:
        """Computes average latencies and total counts."""
        summary = {}
        for name, history in self.latencies.items():
            if history:
                summary[name] = {
                    "avg_ms": round(float(sum(history) / len(history) * 1000), 2),
                    "min_ms": round(float(min(history) * 1000), 2),
                    "max_ms": round(float(max(history) * 1000), 2),
                    "count": len(history)
                }
            else:
                summary[name] = {"avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "count": 0}
                
        # Inject counters
        for name, val in self.counters.items():
            summary[f"count_{name}"] = val
            
        return summary

metrics_tracker = MetricsTracker()

class timer:
    """Context manager to measure latency of code blocks easily."""
    def __init__(self, metric_name: str):
        self.metric_name = metric_name
        self.start_time = None
        
    def __enter__(self):
        self.start_time = time.perf_counter()
        metrics_tracker.increment_counter(self.metric_name)
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.perf_counter() - self.start_time
        metrics_tracker.record_latency(self.metric_name, duration)

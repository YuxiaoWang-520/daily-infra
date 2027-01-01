81: ### Required Environment Variables
82: 
83: - `NCCL_PROFILER_PLUGIN=/path/to/nccl/plugins/profiler/inspector/libnccl-profiler-inspector.so`
84:   Loads the Inspector plugin into NCCL.
85: - `NCCL_INSPECTOR_ENABLE=1`
86:   Enables the Inspector plugin.
87: 
88: ### Optional Environment Variables
89: 
90: - `NCCL_INSPECTOR_ENABLE_P2P=<0|1>` (default: `1`)
91:   Enables or disables P2P tracking.
92: - `NCCL_INSPECTOR_DUMP_THREAD_ENABLE=<0|1>` (default: `1`)
93:   Enables or disables the internal dump thread.
94: - `NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=<interval>` (default: `-1`)
95:   Sets the interval (in microseconds) for the internal dump thread to write output. A value of `-1` (default) disables periodic dumping — output is written only at communicator teardown/finalization. A value of `0` enables continuous dumping (dumps as fast as possible). Set to a positive value to enable periodic dumps at the specified interval (e.g., `500` for every 500 µs). When Prometheus mode is enabled (`NCCL_INSPECTOR_PROM_DUMP=1`), a minimum of `30000000` (30 seconds) is enforced to align with the node exporter polling interval.
96: - `NCCL_INSPECTOR_DUMP_DIR=<output_dir>`
97:   Sets the output directory for logs. If not set, defaults to `nccl-inspector-unknown-jobid` or `nccl-inspector-<slurm_job_id>` if running under SLURM.
98: - `NCCL_INSPECTOR_DUMP_VERBOSE=<0|1>` (default: `0`)
99:   Enables verbose output including event trace information.
100: - `NCCL_INSPECTOR_PROM_DUMP=<0|1>` (default: `0`)
101:   Enables Prometheus format for textfile node exporter output instead of custom JSON.
102: - `NCCL_INSPECTOR_PROM_DUMP_STATS=<0|1>` (default: `0`)
103:   In Prometheus mode, additionally emit the per-device stats metrics (`nccl_collectives_total`, `nccl_collectives_dropped_total`, `nccl_p2p_total`, `nccl_p2p_dropped_total`). Off by default to keep the default Prometheus output minimal; enable it to plumb drop/rate signals to a dashboard. Has no effect on JSON mode (whose per-dump `dump_stats` record is always emitted) or OTLP mode (whose equivalent stats ride under `NCCL_INSPECTOR_OTEL_VERBOSE`).
104: - `NCCL_INSPECTOR_OTEL_EXPORT=<0|1>` (default: `0`)
105:   Enables OTLP HTTP metrics export. Accepted values are `0` (disabled) and `1` (enabled). Default OTLP export emits aggregated bucket metrics.
106: - `NCCL_INSPECTOR_OTEL_VERBOSE=<0|1>` (default: `0`)
107:   Enables high-cardinality per-operation OTLP data points for temporary investigations. Accepted values are `0` (aggregated) and `1` (per operation).
108: - `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=<http-url>` (default: `http://localhost:4318/v1/metrics`)
109:   Sets the OTLP HTTP metrics endpoint. Only `http://` endpoints are supported (`https://` is not). This does not need to be set when the collector uses the default OTLP HTTP metrics endpoint (`http://localhost:4318/v1/metrics`). Set it only when the collector listens on a different host, port, or path. `OTEL_EXPORTER_OTLP_ENDPOINT` is used as a fallback. If the endpoint has no path, `/v1/metrics` is appended. An unsupported endpoint disables OTLP export at init (no drain/export).
110: - `OTEL_EXPORTER_OTLP_METRICS_TIMEOUT=<milliseconds>` (default: `2000`)
111:   Sets the OTLP HTTP export timeout. `OTEL_EXPORTER_OTLP_TIMEOUT` is used as a fallback. Values must be positive milliseconds.
112: - `OTEL_EXPORTER_OTLP_METRICS_HEADERS=<key=value,...>`
113:   Optional comma-separated OTLP HTTP headers. `OTEL_EXPORTER_OTLP_HEADERS` is used as a fallback.
114:   Example: `export OTEL_EXPORTER_OTLP_METRICS_HEADERS='Authorization=Bearer <token>,X-Scope-OrgID=nccl'`
115: - `OTEL_SERVICE_NAME=<name>` (default: `nccl-inspector`)
116:   Sets the OTLP `service.name` resource attribute.
117: - `OTEL_RESOURCE_ATTRIBUTES=<key=value,...>`
118:   Adds OTLP resource attributes. Explicit `OTEL_SERVICE_NAME` overrides `service.name` from this list.
119:   Example: `export OTEL_RESOURCE_ATTRIBUTES='deployment.environment=test,cluster=example-gpu-cluster,team=example-team'`
120: - `NCCL_INSPECTOR_DUMP_MIN_SIZE_BYTES=<bytes>` (default: `8192`)
121:   Minimum message size (bytes) to be tracked by inspector.
122: - `NCCL_INSPECTOR_DUMP_COLL_RING_SIZE=<entries>` (default: `1024`)
123:   Per-communicator completed-collective ring buffer capacity.
124: - `NCCL_INSPECTOR_DUMP_P2P_RING_SIZE=<entries>` (default: `1024`)
125:   Per-communicator completed-P2P ring buffer capacity.
126: 
127:   If operations complete faster than the dump thread drains the ring, the oldest
128:   entries are overwritten before they can be dumped. When this happens the
129:   Inspector logs a one-time warning and reports drop counts in the output
130:   (`dropped_total` / `dropped_since_last_dump` in the JSON `dump_stats` record;
131:   `nccl_collectives_dropped_total` / `nccl_p2p_dropped_total` in Prometheus/OTLP
132:   stats). Increasing the ring size retains more entries under bursts.
133: - `NCCL_INSPECTOR_COLL_POOL_SIZE=<entries>` (default: `256`)
134:   Collective pool initial size/stride.
135: - `NCCL_INSPECTOR_P2P_POOL_SIZE=<entries>` (default: `256`)
136:   P2P pool initial size/stride.
137: - `NCCL_INSPECTOR_COMM_POOL_SIZE=<entries>` (default: `256`)
138:   Comm pool initial size/stride.
139: - `NCCL_INSPECTOR_REQUIRE_KERNEL_TIMING=<0|1>` (default: `1`)
140:   When enabled (default), only events with GPU-based kernel timing (`kernel_gpu`) are recorded. Events that fall back to CPU-measured timing (`kernel_cpu` or `collective_cpu`) are silently discarded. Set to `0` to restore the previous fallback behaviour and retain all events regardless of timing source.
141: 

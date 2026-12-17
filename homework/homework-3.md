---
title: "HW3. Cloud-Connected IoT Monitoring & Remote Control System"
---

# Submission Deadline: 15 January 2027

# Introduction

This homework focuses on the the communication components of the **Smart Hygrometer** system. The system will:

1. Stream periodic temperature and humidity readings from the Raspberry Pi (RPI) to Deepnote over **MQTT**.
2. Compute real-time summary statistics and detect comfort-threshold violations in a **Deepnote Cloud Bridge**, saving raw timeseries and alert logs into **Redis Cloud**.
3. Expose a **CherryPy REST API** on Deepnote that allows clients to query aggregated device statistics, inspect alert logs, and dynamically update per-device sampling intervals and temperature thresholds.
4. Propagate configuration updates from the REST server back down to the RPI via an **MQTT control topic**, dynamically altering the monitoring behavior without restarting it.
5. Visualize device telemetry and system alerts in an interactive **Deepnote Dashboard**.

For simplicity, do not include the Voice User Interface in the deliverables of this homework.

# System Architecture

The end-to-end architecture consists of four interacting components:

```text
┌─────────────────────────┐                         ┌─────────────────────────────────┐
│     Raspberry Pi 4      │   MQTT (Telemetry)      │     Deepnote Cloud Bridge       │
│  ┌───────────────────┐  ├────────────────────────►│       (bridge.ipynb)            │
│  │ DHT-11 Sensor     │  │  <group_id>/telemetry   │  • Parses JSON payloads         │
│  │ Sampling Loop     │  │                         │  • Checks T > T_max alerts      │
│  └───────────────────┘  │   MQTT (Control)        │  • Writes to Redis Cloud        │
│  ┌───────────────────┐  │◄────────────────────────┤                                 │
│  │ MQTT Config Sub   │  │  <group_id>/config/<mac>└────────────────┬────────────────┘
│  └───────────────────┘  │                                          │ redis-py
└─────────────────────────┘                                          ▼
                                                           ┌───────────────────┐
┌─────────────────────────┐   HTTP / REST (JSON)    ┌──────┴───────────────────┴──────┐
│   Deepnote Dashboard    ├────────────────────────►│      Deepnote REST Server       │
│   (dashboard.ipynb)     │   GET /stats/{mac}      │       (rest_server.ipynb)       │
│  • Remote configuration │   GET /alerts/{mac}     │  • CherryPy MethodDispatcher    │
│  • Telemetry & alert    │   PUT /config/{mac}     │  • Reads/updates Redis Cloud    │
│    visualization        │                         │  • Publishes MQTT config msgs   │
└─────────────────────────┘                         └─────────────────────────────────┘
```

# Exercises

Complete these tasks in order. All MQTT communication must use the public broker `broker.emqx.io` on port `1883` and isolate your group's traffic using your assigned group identifier (e.g., `ecai27/groupN/...`).

## 1. Bidirectional Edge Node on Raspberry Pi 4 (`edge_node.py`) (1.5 points)

Develop a Python script named `edge_node.py` to run on the Raspberry Pi 4 connected to the DHT-11 sensor. The node must maintain two local configuration parameters initialized at startup:

* `sampling_interval` (`int`, default: `5` seconds, valid range $[1, 30]$ seconds).
* `temp_threshold` (`float`, default: `25.0` $^\circ\text{C}$).

### 1.1 Telemetry Publisher

In the main loop, every `sampling_interval` seconds, the RPI must:

1. Read `temperature` ($^\circ\text{C}$) and `humidity` ($\%\text{RH}$) from the DHT-11 sensor.
2. Obtain the device's network MAC address (e.g., `hex(uuid.getnode())`) and current Unix timestamp in milliseconds (`int(time.time() * 1000)`).
3. Publish a JSON payload to the topic `ecai27/groupN/telemetry` (replacing `N` with your group ID) adhering to the following schema:

| Field | Type | Description |
| ----- | ----- | ----- |
| `mac_address` | `string` | Unique MAC address of the RPI (e.g., `"0xf0b61e0bfe09"`). |
| `timestamp_ms` | `integer` | Measurement timestamp in milliseconds. |
| `temperature` | `float` | Measured ambient temperature in $^\circ\text{C}$. |
| `humidity` | `float` | Measured relative humidity in $\%$. |
| `config` | `object` | Current active node configuration (`{"sampling_interval": 5, "temp_threshold": 25.0}`). |

**Example Telemetry Payload:**

```json
{
  "mac_address": "0xf0b61e0bfe09",
  "timestamp_ms": 1737541200450,
  "temperature": 23.4,
  "humidity": 54.0,
  "config": {
    "sampling_interval": 5,
    "temp_threshold": 25.0
  }
}
```

### 1.2 Remote Configuration Subscriber

Using a non-blocking Paho MQTT background loop (`client.loop_start()`), subscribe to the device-specific control topic:

```text
ecai27/groupN/config/<mac_address>
```

When a JSON configuration message arrives on this topic (e.g., `{"sampling_interval": 2, "temp_threshold": 22.5}`):

1. Parse and validate the incoming fields (`1 <= sampling_interval <= 30` and numeric `temp_threshold`).
2. Update the active configuration variables safely so the main loop adopts the new `sampling_interval` on its very next cycle and includes the updated `config` object in subsequent telemetry packets.
3. Log every received configuration change to standard output.

## 2. Cloud Ingestion & Alerting Bridge (`bridge.ipynb`) (1.5 points)

In Deepnote, complete `bridge.ipynb` to `ecai27/groupN/telemetry` and process incoming edge telemetry into **Redis Cloud**:

1. **TimeSeries Storage:** For each valid telemetry message, append the measurements to two Redis TimeSeries keys (creating them if they do not exist):
   * `<mac_address>:temperature`
   * `<mac_address>:humidity`

2. **Device Metadata & Configuration State:** Store the device's latest reported configuration and last-seen timestamp in a Redis Hash named `device:<mac_address>:meta` (fields: `sampling_interval`, `temp_threshold`, `last_seen_ms`).

3. **Threshold Violation Alerting:** Compare the incoming `temperature` against the message's `config["temp_threshold"]`. Whenever `temperature > temp_threshold`:
   * Construct an alert JSON record containing `timestamp_ms`, `temperature`, `threshold`, and `excess` (`round(temperature - threshold, 2)`).
   * Push the JSON string to the head of a Redis List named `device:<mac_address>:alerts` and trim the list to keep only the **50 most recent alerts**.
   * Print a formatted warning in the notebook output.

::: {.callout-tip title="Redis Data Structures Code Hints (Hash, List & Range)"}
Use the following `redis-py` snippets to manage device metadata hashes, alert lists, and timeseries range queries across Exercises 2 and 3. Note that unless `decode_responses=True` is passed to `redis.Redis(...)`, values returned from Redis arrive as `bytes` and must be decoded:

```python
import json
import redis

r = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    username=REDIS_USERNAME,
    password=REDIS_PASSWORD,
)

# --- 1. Redis Hash: Device Metadata (device:<mac_address>:meta) ---
meta_key = f"device:{mac_address}:meta"

# Check if the device metadata hash exists (returns 1 if exists, 0 otherwise)
exists = r.exists(meta_key)

# Create or update multiple fields at once (HSET)
r.hset(
    meta_key,
    mapping={
        "sampling_interval": 5,
        "temp_threshold": 25.0,
        "last_seen_ms": 1737541200450,
    },
)

# Update specific fields in an existing hash
r.hset(meta_key, mapping={"sampling_interval": 2, "temp_threshold": 22.0})

# Read all fields from the hash (HGETALL) and decode bytes
raw_meta = r.hgetall(meta_key)
if raw_meta:
    meta = {
        "sampling_interval": int(raw_meta[b"sampling_interval"].decode("utf-8")),
        "temp_threshold": float(raw_meta[b"temp_threshold"].decode("utf-8")),
        "last_seen_ms": int(raw_meta[b"last_seen_ms"].decode("utf-8")),
    }

# Read a single field (HGET)
raw_thresh = r.hget(meta_key, "temp_threshold")  # Returns bytes or None

# --- 2. Redis List: Alert Log (device:<mac_address>:alerts) ---
alerts_key = f"device:{mac_address}:alerts"

# Push alert JSON string to the front of the list and keep only the latest 50
r.lpush(alerts_key, json.dumps(alert_record))
r.ltrim(alerts_key, 0, 49)

# Retrieve the latest `limit` alerts (LRANGE) and parse each JSON entry
raw_alerts = r.lrange(alerts_key, 0, limit - 1)
alerts = [json.loads(item.decode("utf-8")) for item in raw_alerts]

# --- 3. Redis TimeSeries: Sliding Window Query ---
# Returns a list of (timestamp_ms, value) tuples within [start_ms, end_ms]
samples = r.ts().range(f"{mac_address}:temperature", start_ms, end_ms)
values = [val for _, val in samples]
```
:::

## 3. Cloud REST API Server (`rest_server.ipynb`) (2.0 points)

In Deepnote, create the notebook `rest_server.ipynb` using **CherryPy** and `redis-py` to expose the four endpoints specified below. For each endpoint, determine the most appropriate HTTP method (`GET`, `POST`, `PUT`, or `DELETE`) based on its functional description and RESTful design principles. 

### Endpoint 1: `<METHOD> /status`

* **Description:** Health-check endpoint verifying that the CherryPy server and Redis connection are active.
* **Response (`200 OK`):**

  ```json
  {
    "status": "online",
    "redis_connected": true
  }
  ```

### Endpoint 2: `<METHOD> /stats/{mac_address}`

* **Description:** Compute aggregated summary statistics over a sliding time window for the specified device.
* **Path Parameters:** `mac_address` (`string`, required).
* **Query Parameters:** `limit` (`int`, optional, default `10`, must satisfy $\text{limit} \geq 1$). 
* **Behavior:** Query `<mac_address>:temperature` and `<mac_address>:humidity` to retrieve the latest `limit` entries and compute sample count, minimum, maximum, and mean (rounded to 2 decimal places).
* **Status Codes:**
  * `200 OK`: Statistics computed successfully (if 0 samples fall inside the window, return `count: 0` and `null` for `min`, `max`, `mean`).
  * `400 Bad Request`: Missing `mac_address` or non-positive/non-integer `limit`.
  * `404 Not Found`: Device MAC address does not exist in Redis.
* **Response Schema (`200 OK`):**

  ```json
  {
    "mac_address": "0xf0b61e0bfe09",
    "limit": 15,
    "temperature": {"count": 15, "min": 21.8, "max": 24.1, "mean": 22.95},
    "humidity": {"count": 15, "min": 48.0, "max": 55.2, "mean": 51.40}
  }
  ```

### Endpoint 3: `<METHOD> /alerts/{mac_address}`

* **Description:** Retrieve the most recent temperature threshold alerts logged for the specified device.
* **Path Parameters:** `mac_address` (`string`, required).
* **Query Parameters:** `limit` (`int`, optional, default `10`, must satisfy $1 \le \text{limit} \le 50$).
* **Behavior:** Read the latest `limit` entries from `device:<mac_address>:alerts` using `LRANGE`.
* **Status Codes:**
  * `200 OK`: Returns list of parsed alert objects.
  * `400 Bad Request`: Missing `mac_address` or invalid `limit` value.
  * `404 Not Found`: Device MAC address does not exist in Redis.
* **Response Schema (`200 OK`):**

  ```json
  {
    "mac_address": "0xf0b61e0bfe09",
    "count": 2,
    "alerts": [
      {
        "timestamp_ms": 1737541260120, 
        "temperature": 25.6, 
        "threshold": 25.0, 
        "excess": 0.6
      }
    ]
  }
  ```

### Endpoint 4: `<METHOD> /config/{mac_address}`

* **Description:** Update the target sampling interval and temperature alert threshold for a registered edge node and push the new configuration to the RPI via MQTT.
* **Path Parameters:** `mac_address` (`string`, required).
* **Request JSON Body:**

  ```json
  {
    "sampling_interval": 2,
    "temp_threshold": 22.0
  }
  ```

* **Behavior:**
  1. Validate that `sampling_interval` is an integer in $[2, 30]$ and `temp_threshold` is a valid number (`int` or `float`).
  2. Update `device:<mac_address>:meta` in Redis.
  3. Publish the JSON configuration payload to `ecai27/groupN/config/<mac_address>` on `broker.emqx.io` so the RPI applies the update immediately.
* **Status Codes:**
  * `200 OK`: Configuration updated and dispatched over MQTT.
  * `400 Bad Request`: Missing `mac_address`, missing body fields, or out-of-range parameter values.
  * `404 Not Found`: Device MAC address does not exist in Redis.
* **Response Schema (`200 OK`):**

  ```json
  {
    "mac_address": "0xf0b61e0bfe09",
    "sampling_interval": 2,
    "temp_threshold": 22.0,
    "dispatched": true
  }
  ```

## 4. End-to-End Dashboard & Closed-Loop Validation (`dashboard.ipynb`) (1.0 point)

In Deepnote, create `dashboard.ipynb` using `requests` and plotting libraries (e.g., `matplotlib` or Deepnote chart blocks) to demonstrate the closed-loop system while `edge_node.py`, `bridge.ipynb`, and `rest_server.ipynb` are running:

1. Verify `/status` returns `200 OK`, then query `/stats/{mac_address}?limit=30` and print the baseline statistics.
2. Send a `/config/{mac_address}` request setting `sampling_interval` to `1` second and `temp_threshold` slightly *below* your current ambient room temperature (e.g., `20.0` $^\circ\text{C}$) to intentionally trigger threshold alerts.
3. Wait for the RPI to receive the MQTT command, accelerate its sampling rate, and generate alerts. Query `/stats/{mac_address}?window_sec=30` and `/alerts/{mac_address}?limit=5` to confirm both the increased sample count and the newly recorded alerts.
4. Restore `sampling_interval` to `5` seconds and `temp_threshold` to `26.0` $^\circ\text{C}$ via `/config/{mac_address}`. Generate two time-series plots: Temperature vs. Time with a horizontal dashed line indicating the active threshold, and Humidity vs. Time.

# Report

Download the [LaTeX report template](../assets/downloads/HW3_GroupN.tex). Complete the table specifying the chosen HTTP method (`GET`, `POST`, `PUT`, or `DELETE`) for each of the four endpoints in Section 3 and briefly justifying why that method is the most appropriate. Compile the report to `HW3_GroupN.pdf` and rename it replacing `N` with your group number.

# Deliverables

Submit a single ZIP archive named `HW3_GroupN.zip` (replace `N` with your group number, for example `HW3_Group1.zip`) containing:

1. `HW3_GroupN.pdf` — your compiled report.
2. `edge_node.py` — your RPI script (**1.5 points**).
3. `bridge.ipynb` — your Deepnote MQTT-to-Redis ingestion and alerting notebook (**1.5 points**).
4. `rest_server.ipynb` — your Deepnote CherryPy REST API notebook (**2.0 points**).
5. `dashboard.ipynb` — your Deepnote REST client and visualization notebook (**1.0 point**).

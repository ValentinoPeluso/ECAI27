---
title: "6. Communication"
---

## HowTo 1: JSON in Python

**JSON (JavaScript Object Notation)** is a lightweight, text-based data-interchange format used to transmit structured data over a network (e.g., between IoT devices, REST servers, and web applications) or to store configuration/data in files.

### JSON vs. Python String

A common point of confusion is the difference between a **Python dictionary/list** and a **JSON string**:

* When data travels over HTTP or MQTT, it is transmitted as a **plain string (`str`)** formatted according to JSON syntax rules (double quotes for keys/strings, `true`/`false` in lowercase for boolean, `null` instead of `None`).

* Because it is a `str`, you **cannot** access fields directly using keys like `data["temperature"]`—doing so raises a `TypeError`. You must first parse (decode) the JSON string into native Python objects.

### Supported JSON Data Types

JSON supports strings, numbers (integers and floats), booleans, arrays (lists), and nested objects (dictionaries):

```json
{
  "device_id": "0xf0b61e0bfe09",
  "active": true,
  "sampling_rate_hz": 0.5,
  "tags": ["indoor", "lab5", "dht11"],
  "location": {
    "building": "Main",
    "floor": 2
  },
  "last_readings": [
    {"temp": 22.4, "hum": 45.0},
    {"temp": 22.5, "hum": 44.8}
  ]
}

```

### Encoding and Decoding with the `json` Module

Python's built-in `json` module provides four main functions to convert between Python objects and JSON strings or files:

* `json.loads(s)`: **Load String** — parses a JSON-formatted `str` into a Python `dict` or `list`.

* `json.dumps(obj)`: **Dump String** — serializes a Python `dict` or `list` into a JSON-formatted `str`.

* `json.load(fp)` / `json.dump(obj, fp)`: Read from or write directly to a `.json` file object.

```python
import json

# 1. Define a native Python dictionary with nested structures
sensor_data = {
    "device_id": "0xf0b61e0bfe09",
    "active": True,
    "readings": [22.4, 22.5, 22.7],
    "metadata": {"unit": "Celsius", "floor": 2}
}

# 2. Serialize (encode) Python dict -> JSON string
json_str = json.dumps(sensor_data, indent=2)
print("Type:", type(json_str))  # <class 'str'>
print(json_str)

# Note: json_str["device_id"] would raise TypeError: string indices must be integers

# 3. Deserialize (decode) JSON string -> Python dict
parsed_dict = json.loads(json_str)
print("Type:", type(parsed_dict))  # <class 'dict'>
print("Device ID:", parsed_dict["device_id"])
print("First reading:", parsed_dict["readings"][0])
print("Floor:", parsed_dict["metadata"]["floor"])

# 4. Save to and load from a file
with open("sensor.json", "w") as f:
    json.dump(sensor_data, f, indent=2)

with open("sensor.json", "r") as f:
    loaded_from_file = json.load(f)

```

## HowTo 2: Setup Postman for Testing REST APIs

To test and debug HTTP requests before writing Python client code, we will use **Postman**.

1. Download and install Postman from the official website: <https://www.postman.com/downloads/>.

2. Launch Postman. When prompted to sign in or create an account, look at the bottom of the window and click **"Continue without an account"** to select *"Lightweight API Client"*.

3. Click the **`+`** button to open a new HTTP request tab.

4. Set the HTTP method dropdown to **`GET`**, enter the following test URL in the address bar, and click **Send**:

   ```text
   https://jsonplaceholder.typicode.com/users
   
   ```

5. Inspect the response pane at the bottom: verify that the status code is **`200 OK`** and that the response body displays a JSON array of user objects.

## Exercise 1: MQTT in Python with Paho

In this exercise, you will set up a publisher-subscriber pipeline using the `paho-mqtt` library and a public MQTT broker.

::: {.callout-note}
If `paho-mqtt` is not installed in your environment, install it via `pip install paho-mqtt`. Note that `paho-mqtt` v2.x requires specifying `mqtt.CallbackAPIVersion.VERSION2` when instantiating `mqtt.Client()`.
:::

### Starter Code: Basic MQTT Publisher

```python
import time
import paho.mqtt.client as mqtt

BROKER = "broker.emqx.io"
PORT = 1883
STUDENT_ID = "s001122"  # Replace with your student ID

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(BROKER, PORT)
client.loop_start()

try:
    for i in range(5):
        topic = f"{STUDENT_ID}/test"
        payload = f"Hello World {i}"
        client.publish(topic, payload)
        print(f"Published '{payload}' to '{topic}'")
        time.sleep(1)
finally:
    client.loop_stop()
    client.disconnect()

```

### Tasks

1. **1.1 Publisher (Raspberry Pi):** Develop a Python script (`lab5_ex1_pub.py`) that connects to `broker.emqx.io` on port `1883` and publishes:

   * Every **5 seconds**: the current date and time formatted as `dd-mm-yyyy hh:mm:ss` on the topic `<student_id>/datetime` (e.g., `s001122/datetime`).

   * Every **10 seconds**: the current Unix timestamp on the topic `<student_id>/timestamp` (e.g., `s001122/timestamp`).

   * *Hint:* Use a loop with a 1-second sleep and a counter variable (or modulo `%` checks) so both timers run cleanly in a single loop.

2. **1.2 Subscriber (Deepnote):** In a Deepnote notebook, develop an MQTT subscriber using `paho-mqtt` that subscribes **only** to your timestamp topic (`<student_id>/timestamp`) and prints received messages in a human-readable format.

### Starter Code: MQTT Subscriber Skeleton

```python
import paho.mqtt.client as mqtt

BROKER = "broker.emqx.io"
PORT = 1883
TOPIC = "s001122/timestamp"  # Replace with your student ID

def on_connect(client, userdata, flags, reason_code, properties):
    print(f"Connected with result code {reason_code}")
    client.subscribe(TOPIC)

def on_message(client, userdata, msg):
    payload = msg.payload.decode("utf-8")
    print(f"[{msg.topic}] Received timestamp: {payload}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)
client.loop_forever()

```

## Exercise 2: Exploring a REST API with Postman

We will query the **Open-Meteo Weather API**, an open-source weather API that requires no API key or authentication.

* **Base URL:** `https://api.open-meteo.com/v1/forecast`

* **Documentation:** <https://open-meteo.com/en/docs>

### Tasks

In Postman, create and execute `GET` requests (using the **Params** tab to configure query parameters) to retrieve the following data:

1. **Current Weather in Turin:** Retrieve the current weather (`current_weather=true`) for Turin (`latitude=45.07`, `longitude=7.69`). Inspect the JSON response to find the temperature, windspeed, and weather code.

2. **Hourly Temperature & Relative Humidity:** Retrieve hourly temperature and humidity (`hourly=temperature_2m,relative_humidity_2m`) for Turin over a 1-day forecast (`forecast_days=1`).

3. **Different Location & Units:** Retrieve the current weather for New York (`latitude=40.71`, `longitude=-74.01`) with temperature in Fahrenheit (`temperature_unit=fahrenheit`).

4. **Error Handling Inspection:** Send a request with an invalid latitude (e.g., `latitude=999`) and observe the HTTP status code (`400 Bad Request`) and JSON error message returned by the server.

## Exercise 3: REST Client with Python (`requests`)

Now automate the API queries from Exercise 2 using Python's `requests` library.

### Starter Code: Making `GET` Requests with Query Parameters

Instead of manually concatenating query strings onto a URL, pass a Python dictionary to the `params` argument of `requests.get()`:

```python
import requests

url = "https://api.open-meteo.com/v1/forecast"
query_params = {
    "latitude": 45.07,
    "longitude": 7.69,
    "current_weather": "true"
}

response = requests.get(url, params=query_params)

if response.status_code == 200:
    data = response.json()  # Automatically parses JSON response into a dict
    temp = data["current_weather"]["temperature"]
    print(f"Current temperature: {temp} °C")
else:
    print(f"Request failed with status {response.status_code}: {response.text}")

```

### Tasks

Write a command-line Python script named `lab5_ex3.py` that accepts latitude and longitude as CLI arguments (`--lat` and `--lon`) using `argparse`, queries the Open-Meteo API, and prints the current weather and today's minimum/maximum forecasted temperature in a human-readable format.

* **API Query Hint:** Pass `"daily": "temperature_2m_max,temperature_2m_min"`, `"current_weather": "true"`, and `"timezone": "auto"` in your `params` dictionary.

**Example Usage:**

```text
python lab5_ex3.py --lat 45.07 --lon 7.69

```

**Expected Output:**

```text
Location: (45.07, 7.69)
Current Temperature: 18.5 °C (Wind: 6.2 km/h)
Today's Min / Max: 11.2 °C / 20.4 °C

```

## Exercise 4: REST Server with CherryPy and Redis

In this exercise, you will build a RESTful web service using **CherryPy** to manage temperature and humidity sensor timeseries stored in **Redis**.

### HowTo 3: Building REST APIs with CherryPy

CherryPy maps HTTP requests directly to methods on Python objects. To map HTTP methods (`GET`, `POST`, `PUT`, `DELETE`) to class methods, we use CherryPy's `MethodDispatcher`.

#### 1. Endpoint Classes

Every endpoint class you mount in CherryPy must follow these rules:

* **`exposed = True`**: CherryPy blocks all web access to classes and methods by default for security. You **must** set `exposed = True` as a class attribute (or use `@cherrypy.expose`) so CherryPy allows external HTTP requests to reach it.

* **HTTP Method Names**: Define methods named `GET`, `POST`, `PUT`, and `DELETE` inside your class.

* **Path Parameters (`*args`)**: Any URL segments appearing *after* the mounted endpoint path are passed as positional arguments (`*args`). For example, if a class is mounted at `/sensor`, a request to `GET /sensor/0xf0b61e0bfe09` calls `GET(self, *args, **kwargs)` with `args = ('0xf0b61e0bfe09',)`.

* **Query Parameters (`**kwargs`)**: Any URL query parameters after `?` are passed as keyword arguments (`**kwargs`). For example, `GET /sensors?min_t_samples=10` calls `GET(self, *args, **kwargs)` with `kwargs = {'min_t_samples': '10'}` (note that query values always arrive as strings!).

* **JSON Request & Response Bodies**:

  * Use `@cherrypy.tools.json_in()` to automatically parse incoming JSON payloads into `cherrypy.request.json`.

  * Use `@cherrypy.tools.json_out()` to automatically serialize a returned Python `dict` or `list` into a JSON HTTP response.

  * Raise `cherrypy.HTTPError(status_code, message)` to return HTTP error responses (`400`, `404`, `409`, etc.).

```python
import cherrypy

class ExampleResource:
    exposed = True  # REQUIRED: makes this class reachable via HTTP

    @cherrypy.tools.json_out()
    def GET(self, *args, **kwargs):
        # Example: GET /example/item1?filter=active
        # args   -> ('item1',)
        # kwargs -> {'filter': 'active'}
        if len(args) == 0:
            raise cherrypy.HTTPError(400, "Missing item ID in path")

        item_id = args[0]
        filter_val = kwargs.get("filter", "none")
        return {"item_id": item_id, "filter": filter_val}

    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def POST(self, *args, **kwargs):
        # Access parsed JSON request body
        body = cherrypy.request.json
        if "name" not in body:
            raise cherrypy.HTTPError(400, "Missing 'name' in request body")
        return {"created": body["name"]}

```

#### 2. Configuring and Running the CherryPy Server

The main server block configures the host/port, enables `MethodDispatcher`, mounts each endpoint class to its URL path, and starts the server:

```python
import cherrypy

if __name__ == "__main__":
    # Global server configuration
    cherrypy.config.update({
        "server.socket_host": "0.0.0.0",
        "server.socket_port": 8080,
    })

    # Enable REST MethodDispatcher for all mounted endpoints
    conf = {
        "/": {
            "request.dispatch": cherrypy.dispatch.MethodDispatcher(),
        }
    }

    # Mount endpoint instances to URL paths
    cherrypy.tree.mount(ExampleResource(), "/example", conf)

    # Start the CherryPy engine
    cherrypy.engine.start()
    cherrypy.engine.block()

```

::: {.callout-tip}
**Running CherryPy in Deepnote:**

1. In your Deepnote project, open the **Machine** tab (right sidebar) and enable **Incoming connections**.

2. Copy the generated public tunnelling URL (e.g., `https://<project-id>.deepnoteproject.com`).

3. Ensure your CherryPy server listens on `0.0.0.0` and port `8080` (Deepnote's default forwarded port).

4. Remember to restart/interrupt the notebook cell whenever you modify your CherryPy server code!
:::

### API Specifications

#### Resource: `Sensor`

| Parameter | Type | Description |
| ----- | ----- | ----- |
| `mac_address` | `string` | MAC address of the sensor node (e.g., `"0xf0b61e0bfe09"`). |
| `t_samples` | `int` | Number of temperature samples stored in Redis. |
| `t_retention` | `int` | Temperature retention period in milliseconds. |
| `h_samples` | `int` | Number of humidity samples stored in Redis. |
| `h_retention` | `int` | Humidity retention period in milliseconds. |

### Redis TimeSeries Code Hints

Use these `redis-py` snippets to implement your endpoints:

```python
import redis

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, username=REDIS_USERNAME, password=REDIS_PASSWORD)

# 1. Check if a sensor timeseries exists
exists = r.exists(f"{mac_address}:temperature")  # Returns 1 if exists, 0 otherwise

# 2. Create temperature & humidity timeseries with 1-day retention (86400000 ms)
r.ts().create(f"{mac_address}:temperature", retention_msecs=86400000)
r.ts().create(f"{mac_address}:humidity", retention_msecs=86400000)

# 3. List all monitored sensor MAC addresses
temp_keys = r.keys("*:temperature")  # Returns list of bytes, e.g. [b'0xf0b61e0bfe09:temperature']
mac_addresses = [k.decode("utf-8").split(":")[0] for k in temp_keys]

# 4. Retrieve sample count and retention period for a timeseries
t_info = r.ts().info(f"{mac_address}:temperature")
t_samples = t_info.total_samples
t_retention = t_info.retention_msecs

# 5. Update retention period of an existing timeseries
r.ts().alter(f"{mac_address}:temperature", retention_msecs=new_t_retention)
r.ts().alter(f"{mac_address}:humidity", retention_msecs=new_h_retention)

# 6. Delete sensor timeseries
r.delete(f"{mac_address}:temperature", f"{mac_address}:humidity")

```

### Incremental Development & Testing Guide

Build your Deepnote REST Server notebook and your local Python client script (`lab5_ex4_client.py`) **incrementally**, validating each endpoint in Postman first before automating it in Python.

#### Step 1: Server Health Check (`GET /status`)

* **Server (`Deepnote`):** Create a `StatusService` class mounted at `/status` implementing `GET`:

  * **Response (`200 OK`):** `{"status": "online"}`

* **Postman Test:** Send `GET <deepnote_url>/status` and verify you receive `200 OK` with `{"status": "online"}`.

* **Python Client (`lab5_ex4_client.py`):** Start your client script by querying `/status`. If the status code is not `200` or `"status" != "online"`, print an error message and exit.

#### Step 2: Register & List Sensors (`POST /sensors` and `GET /sensors`)

* **Server (`Deepnote`):** Create a `SensorsService` class mounted at `/sensors`:

  * **`POST /sensors`:**

    * **Body:** `{"mac_address": "0xf0b61e0bfe09"}`

    * **Behavior:** Create `<mac_address>:temperature` and `<mac_address>:humidity` timeseries with a 1-day retention (`86400000` ms).

    * **Status Codes:** `200 OK` on success; `400 Bad Request` if `mac_address` is missing from the JSON body; `409 Conflict` if the sensor already exists in Redis.

  * **`GET /sensors`:**

    * **Optional Query Parameters:** `min_t_samples` (`int`), `min_h_samples` (`int`). Return only sensors whose `t_samples >= min_t_samples` (if provided) and `h_samples >= min_h_samples` (if provided).

    * **Response (`200 OK`):**

      ```json
      {
        "sensors": [
          {
            "mac_address": "0xf0b61e0bfe09",
            "t_samples": 10,
            "t_retention": 86400000,
            "h_samples": 10,
            "h_retention": 86400000
          }
        ],
        "count": 1
      }
      ```

* **Postman Test:**

  1. Send `POST <deepnote_url>/sensors` with raw JSON body `{"mac_address": "0xdca632c91d8d"}` (remember to set Body type to **raw -> JSON**).

  2. Repeat the same `POST` request and verify you receive `409 Conflict`.

  3. Send `GET <deepnote_url>/sensors` and `GET <deepnote_url>/sensors?min_t_samples=5` to verify listing and query filtering.

* **Python Client:** Extend `lab5_ex4_client.py` to:

  1. Add a sensor (`POST /sensors` using `requests.post(..., json=payload)`).

  2. Fetch and print all sensors (`GET /sensors`).

  3. Fetch and print sensors with `min_t_samples=10` (`GET /sensors` using `params={"min_t_samples": 10}`).

#### Step 3: Manage Individual Sensors (`GET`, `PUT`, `DELETE /sensor/{mac_address}`)

* **Server (`Deepnote`):** Create a `SensorService` class mounted at `/sensor` that extracts `mac_address` from `args[0]`:

  * **`GET /sensor/{mac_address}`:** Return the `Sensor` JSON object (`200 OK`). Return `400 Bad Request` if `mac_address` is omitted from the path, or `404 Not Found` if it does not exist in Redis.

  * **`PUT /sensor/{mac_address}`:**

    * **Body:** `{"t_retention": 172800000, "h_retention": 86400000}`

    * **Behavior:** Update temperature and humidity retention periods in milliseconds (`200 OK`). Return `400 Bad Request` if `mac_address` or either retention field is missing; return `404 Not Found` if the sensor does not exist.

  * **`DELETE /sensor/{mac_address}`:** Delete both timeseries for the sensor (`200 OK`). Return `400 Bad Request` if `mac_address` is missing, or `404 Not Found` if it does not exist.

* **Postman Test:**

  1. Send `GET <deepnote_url>/sensor/0xdca632c91d8d` (and test with a non-existent MAC like `0xaaa` to verify `404`).

  2. Send `PUT <deepnote_url>/sensor/0xdca632c91d8d` with JSON body `{"t_retention": 172800000, "h_retention": 86400000}` to update temperature retention to 2 days.

  3. Send `DELETE <deepnote_url>/sensor/0xdca632c91d8d` and verify via `GET /sensors` that it was removed.

* **Python Client:** Complete `lab5_ex4_client.py` to:

  1. Update the created sensor's `t_retention` to 2 days (`172800000` ms) using `requests.put(...)`.

  2. Retrieve the single sensor (`GET /sensor/{mac_address}`) and print its updated retention period to confirm the change.

  3. Delete the sensor (`requests.delete(...)`).

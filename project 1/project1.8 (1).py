import subprocess
import time
import requests

print("Starting Flask API in background...")
proc = subprocess.Popen(["C:/Users/vishn/AppData/Local/Programs/Python/Python313/python.exe", "api.py"])
time.sleep(4) # allow server to boot

data = {'history': [150]*11 + [195]}
print("\n--- Sending Warmup POST Request ---")
try:
    r1 = requests.post('http://127.0.0.1:5000/predict', json=data)
    print(r1.json())
except Exception as e:
    print(f"Warmup Failed: {e}")

print("\n--- Sending Actual Latency POST Request ---")
try:
    start = time.time()
    r2 = requests.post('http://127.0.0.1:5000/predict', json=data)
    network_latency = (time.time() - start) * 1000
    print(f"Network Round-Trip Time: {network_latency:.2f} ms")
    print("Response Body:", r2.json())
except Exception as e:
    print(f"Latency Request Failed: {e}")

print("\nKilling server...")
proc.terminate()

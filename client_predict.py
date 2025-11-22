"""
Client script to call the running web server /predict endpoint with an image
Usage:
  python client_predict.py data/CASIA2/real/real_0000.jpg
"""
import sys
import requests

BASE_URL = "http://127.0.0.1:5000"

if len(sys.argv) < 2:
    print("Usage: python client_predict.py <image_path>")
    sys.exit(1)

image_path = sys.argv[1]

files = { 'file': open(image_path, 'rb') }
resp = requests.post(f"{BASE_URL}/predict", files=files, timeout=30)
print("Status:", resp.status_code)
print(resp.json())

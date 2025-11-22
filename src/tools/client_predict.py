import argparse
import json
import os
import sys

try:
    import requests
except ImportError:
    print("ERROR: The 'requests' package is not installed. Please install it in your environment.")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Send an image to the IFD web app /predict endpoint.")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--url", default="http://127.0.0.1:5001/predict", help="Predict endpoint URL")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        print(f"File not found: {args.image}")
        sys.exit(2)

    with open(args.image, "rb") as f:
        files = {"file": (os.path.basename(args.image), f, "application/octet-stream")}
        try:
            resp = requests.post(args.url, files=files, timeout=60)
        except Exception as e:
            print(f"Request failed: {e}")
            sys.exit(3)

    print(f"Status: {resp.status_code}")
    try:
        data = resp.json()
        print(json.dumps(data, indent=2))
    except Exception:
        print(resp.text)


if __name__ == "__main__":
    main()

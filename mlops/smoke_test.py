"""Vérifier une API en marche : python mlops/smoke_test.py URL

La clé éventuelle est lue dans la variable API_KEY.
"""

import json
import os
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def call(url, body=None):
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": os.getenv("API_KEY", "")
    }
    data = None if body is None else json.dumps(body).encode()

    with urlopen(Request(url, data, headers), timeout=10) as response:
        return json.load(response)


def wait_until_ready(url, timeout=60):
    deadline = time.monotonic() + timeout

    while True:
        try:
            return call(f"{url}/health")
        except (URLError, ConnectionError, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def main():
    url = sys.argv[1].rstrip("/")
    print("Santé :", wait_until_ready(url))

    transaction = {
        "Time": 61290.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 11.5
    }
    result = call(f"{url}/predict", transaction)
    print("Prédiction :", result)

    if result["is_fraud"]:
        sys.exit("Une transaction moyenne ne doit pas être une fraude.")


if __name__ == "__main__":
    main()

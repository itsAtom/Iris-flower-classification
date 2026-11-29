
import joblib
import numpy as np
from http.server import BaseHTTPRequestHandler
import json
import os

model_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "iris_model.pkl"
)

model = joblib.load(model_path)

class handler(BaseHTTPRequestHandler):

    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            data = json.loads(self.rfile.read(length))

            measurements = [
                float(data["sepal_length"]),
                float(data["sepal_width"]),
                float(data["petal_length"]),
                float(data["petal_width"])
            ]

            prediction = model.predict([measurements])[0]

            species = {
                0: "Setosa",
                1: "Versicolor",
                2: "Virginica"
            }

            result = {
                "prediction": species[int(prediction)]
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        except Exception as error:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"error": str(error)}).encode()
            )

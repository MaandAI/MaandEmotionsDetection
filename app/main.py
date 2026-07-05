import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
import os
from app.inference import predict_emotion

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

app = FastAPI(title="Emotion Detection API")


@app.get("/", response_class=HTMLResponse)
def read_root():
    html_path = os.path.join(os.path.dirname(__file__), "webcam_test.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Emotion Detection API Running</h1><p>webcam_test.html not found.</p>")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):

    await websocket.accept()

    print("Client connected")

    import base64

    try:
        while True:

            # receive image as base64 string
            data = await websocket.receive_text()

            try:
                # If it's a data URL, extract the base64 data after the comma
                if "," in data:
                    data = data.split(",", 1)[1]

                image_bytes = base64.b64decode(data)
                nparr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as decode_err:
                print("Decode error:", decode_err)
                await websocket.send_json({"emotion": "Invalid frame encoding"})
                continue

            if frame is None:
                await websocket.send_json({"emotion": "Invalid frame"})
                continue

            # predict
            try:
                emotion = predict_emotion(frame)
                # send result as JSON object
                await websocket.send_json({"emotion": emotion})
            except Exception as pred_err:
                print("Prediction error:", pred_err)
                await websocket.send_json({"emotion": f"Error: {str(pred_err)}"})

    except Exception as e:
        print("Connection closed:", e)
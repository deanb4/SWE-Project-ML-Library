###
# The web server for the digit recognizer
# Run it from the app folder:
# cd app
# python -m uvicorn server:app --reload
# ###

from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import sys
from fastapi.staticfiles import StaticFiles
from digit_model import DigitModel, image_to_pixels

ROOT = Path(__file__).resolve().parent.parent
# DLL_PATH = ROOT / "build" / "Release" / "cnn_api.dll"
# WEIGHTS_PATH = ROOT / "cnn.bin"
# The same C++ is built as cnn_api.dll on Windows and as libcnn_api.so on Linux (the Fly server)
if sys.platform == "win32":
    DLL_PATH = ROOT / "build" / "Release" / "cnn_api.dll"
else:
    DLL_PATH = ROOT / "build" / "libcnn_api.so"
WEIGHTS_PATH = ROOT / "cnn.bin"
WEB_DIR = ROOT / "web" / "dist"   # the built website, from `npm run build` in web/

model = DigitModel(DLL_PATH, WEIGHTS_PATH)

app = FastAPI(title="CNN Model")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/predict")
async def predict(file: UploadFile):
    #Takes an image of one handwritten digit,
    # returns the predicted digit and the probability
    # of each digit 0-9. 
    try:
        pixels = image_to_pixels(await file.read())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    probabilities = model.predict(pixels)
    return {
        "prediction": int(probabilities.argmax()),
        "probabilities": [round(float(p),4) for p in probabilities]
    }

# Serve the website from this same server, so the page and /predict share one address.
# Mounted last so /predict above is matched first. Skipped if the site hasn't been built.
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
# to run app.py
# pip install fastapi uvicorn python-multipart joblib easyocr pdf2image pillow filetype psutil python-docx
# pip install scikit-learn==1.7.0 pandas matplotlib seaborn nltk


from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil, os, tempfile
import joblib
import easyocr
from pdf2image import convert_from_path
from PIL import Image
import filetype
import logging 
import psutil 
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from docx import Document

logging.basicConfig(level = logging.ERROR)

import warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")

app = FastAPI()

#to handle cors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Open for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
# print("[DEBUG] CORS Middleware is active")


model = joblib.load("./model/final_model.pkl")
label_encoder = joblib.load("./model/label_encoder.pkl")
known_labels = set(label_encoder.classes_)
reader = easyocr.Reader(['en'])

@app.post("/predict")
async def predict_tag(files: List[UploadFile] = File(...)):
    responses = []

    for file in files:
        try:
            file_ext = file.filename.split('.')[-1].lower()

            # Save to temp file with correct extension
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
                shutil.copyfileobj(file.file, tmp)
                temp_file_path = tmp.name

            # ----- DOCX -----
            if file_ext == 'docx':
                try:
                    doc = Document(temp_file_path)
                    extracted_text = ' '.join([para.text for para in doc.paragraphs])
                except Exception as e:
                    raise ValueError(f"Failed to read DOCX: {str(e)}")

            # ----- PDF -----
            elif file_ext == 'pdf':
                images = convert_from_path(temp_file_path)
                if not images:
                    raise ValueError("No pages found in PDF")
                image = images[0]
                temp_img_path = temp_file_path + ".jpg"
                image.save(temp_img_path, "JPEG")
                result = reader.readtext(temp_img_path, detail=0)
                extracted_text = ' '.join(result)
                os.remove(temp_img_path)

            # ----- Image -----
            else:
                kind = filetype.guess(temp_file_path)
                if not kind or not kind.mime.startswith("image"):
                    raise ValueError(f"Unsupported image format: {file_ext}")
                result = reader.readtext(temp_file_path, detail=0)
                extracted_text = ' '.join(result)

            # ----- Prediction -----
            proba = model.predict_proba([extracted_text])[0]
            max_proba = max(proba)
            pred_index = proba.argmax()
            threshold = 0.7

            if max_proba < threshold:
                predicted_tag = "Others"
            else:
                predicted_tag = label_encoder.inverse_transform([pred_index])[0]

            responses.append({
                "filename": file.filename,
                "predicted_tag": predicted_tag
            })

        except Exception as e:
            logging.exception(f"[ERROR] Failed for {file.filename}")
            responses.append({
                "filename": file.filename,
                "error": str(e)
            })
        finally:
            try:
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)
            except:
                pass

    return JSONResponse(content=responses)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
    
    

import base64

import cv2
import gradio as gr
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from inference import THRESHOLD, analyze, to_gray

MAX_BYTES = 10 * 1024 * 1024
DISCLAIMER = 'Educational demo only. Not a medical device and not a substitute for a radiologist.'

app = FastAPI(title='Bone Fracture Detection API', version='1.0.0')


def encode_png(bgr):
    ok, buf = cv2.imencode('.png', bgr)
    return base64.b64encode(buf.tobytes()).decode()


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(file: UploadFile = File(...), gradcam: bool = False):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail='File too large (max 10 MB)')
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail='Could not read the image')
    result = analyze(to_gray(img))
    body = {
        'probability': round(result['probability'], 4),
        'threshold': THRESHOLD,
        'prediction': 'fracture_suspected' if result['fracture_suspected'] else 'no_fracture_detected',
        'disclaimer': DISCLAIMER,
    }
    if gradcam:
        body['gradcam_png_base64'] = encode_png(result['overlay'])
    return body


def ui_predict(img):
    if img is None:
        return 'Please upload an X-ray image.', None
    result = analyze(to_gray(np.asarray(img), rgb=True))
    verdict = 'Fracture suspected' if result['fracture_suspected'] else 'No fracture detected'
    text = (f"{verdict}\nFracture score: {result['probability']:.2f} "
            f"(decision threshold {THRESHOLD:.2f})\n\n{DISCLAIMER}")
    return text, result['overlay'][:, :, ::-1]


demo = gr.Interface(
    fn=ui_predict,
    inputs=gr.Image(type='numpy', label='X-ray image'),
    outputs=[gr.Textbox(label='Result'),
             gr.Image(label='Grad-CAM (where the model looked)')],
    title='Bone Fracture Detection (educational demo)',
    description=DISCLAIMER,
)

app = gr.mount_gradio_app(app, demo, path='/')

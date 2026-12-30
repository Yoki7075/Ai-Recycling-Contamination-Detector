"""Phone-friendly photo detection served by the laptop."""
import base64
import io
from pathlib import Path
from threading import Lock

import cv2
import torch
from flask import Flask, jsonify, render_template_string, request
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "best.pt"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000
model = YOLO(str(WEIGHTS))
device = 0 if torch.cuda.is_available() else "cpu"
inference_lock = Lock()

PAGE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecySort AI</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f4;color:#16352f;font:16px system-ui,sans-serif}
main{max-width:720px;margin:auto;padding:22px 16px 40px}h1{margin:0;font-size:30px}
p{line-height:1.5;color:#47635c}.card{background:white;border-radius:18px;padding:20px;margin:16px 0;box-shadow:0 2px 12px #173b3010}
.action{display:block;text-align:center;background:#087c65;color:white;border-radius:12px;padding:15px;margin:10px 0;font-weight:650;cursor:pointer}
.secondary{background:#e2efeb;color:#175441}input[type=file]{position:absolute;width:1px;height:1px;opacity:0}
input:focus-visible + label{outline:3px solid #087c65}input[type=range]{width:100%}
img{width:100%;height:auto;border-radius:12px}#status{min-height:24px}li{margin:8px 0}
</style></head><body><main>
<h1>RecySort AI</h1><p>Photograph waste to detect paper, cardboard, plastic and metal.</p>
<section class="card">
<input id="camera" type="file" accept="image/*" capture="environment">
<label class="action" for="camera">Take a photo</label>
<input id="gallery" type="file" accept="image/*">
<label class="action secondary" for="gallery">Choose from gallery</label>
<label for="conf">Confidence threshold <strong id="value">0.45</strong></label>
<input id="conf" type="range" min="0.15" max="0.90" step="0.05" value="0.45">
<p id="status" role="status">Choose a photo to run detection.</p>
</section>
<section id="result" class="card" hidden>
<h2>Detection result</h2><img id="preview" alt="Image with detection boxes">
<ul id="items"></ul></section>
<p>Images are processed on your laptop. Detection may be incorrect.</p>
<script>
const conf=document.getElementById('conf'), statusBox=document.getElementById('status');
conf.oninput=()=>document.getElementById('value').textContent=Number(conf.value).toFixed(2);
async function detect(event){
 const file=event.target.files[0]; if(!file)return;
 const data=new FormData(); data.append('image',file); data.append('conf',conf.value);
 statusBox.textContent='Detecting…'; document.getElementById('result').hidden=true;
 try{
  const response=await fetch('/detect',{method:'POST',body:data});
  const result=await response.json();
  if(!response.ok)throw new Error(result.error||'Detection failed');
  document.getElementById('preview').src='data:image/jpeg;base64,'+result.image;
  const list=document.getElementById('items'); list.replaceChildren();
  for(const item of result.items){
   const li=document.createElement('li'); li.textContent=item.label+' — '+Math.round(item.conf*100)+'%'; list.appendChild(li);
  }
  if(!result.items.length){const li=document.createElement('li');li.textContent='No objects detected.';list.appendChild(li);}
  document.getElementById('result').hidden=false; statusBox.textContent='Detection complete.';
 }catch(err){statusBox.textContent=err.message||'Could not process photo.';}
 finally{event.target.value='';}
}
document.getElementById('camera').onchange=detect;
document.getElementById('gallery').onchange=detect;
</script></main></body></html>
"""


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Photo exceeds the 15 MB limit."), 413


@app.post("/detect")
def detect():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Choose an image first."), 400
    try:
        conf = float(request.form.get("conf", "0.45"))
        if not 0.15 <= conf <= 0.90:
            raise ValueError("Invalid confidence")
        with Image.open(upload.stream) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
            photo.thumbnail((1600, 1600))
            frame = cv2.cvtColor(__import__("numpy").array(photo), cv2.COLOR_RGB2BGR)
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error="Use a valid JPG, PNG or WebP photo."), 400
    try:
        with inference_lock:
            result = model.predict(frame, conf=conf, device=device, verbose=False)[0]
            items = [{"label": model.names[int(c)], "conf": float(s)}
                     for c,s in zip(result.boxes.cls.cpu(), result.boxes.conf.cpu())]
            annotated = result.plot()
        ok, encoded = cv2.imencode(".jpg", annotated)
        if not ok:
            raise RuntimeError("Image encoding failed")
        return jsonify(image=base64.b64encode(encoded.tobytes()).decode("ascii"), items=items)
    except Exception:
        app.logger.exception("Detection failed")
        return jsonify(error="Detection failed on the laptop. Check the terminal."), 500


if __name__ == "__main__":
    from waitress import serve
    print("RecySort mobile web is running on port 8502. Press Ctrl+C to stop.", flush=True)
    serve(app, host="0.0.0.0", port=8502, threads=4)

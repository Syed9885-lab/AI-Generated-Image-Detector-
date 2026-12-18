import os
import base64, html
from flask import Flask, jsonify, request
from inference import ImageDetector, InputError
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
detector = ImageDetector(num_threads=int(os.environ.get('TORCH_THREADS', '1')))
FORM = '<!doctype html><title>AI-generated image detector</title>\n<h2>AI-generated image detector (CIFAKE SmallCNN)</h2>\n<form method=post action=/predict enctype=multipart/form-data>\n<input type=hidden name=ui value=1>\n<input type=file name=file accept=.png,.jpg,.jpeg> <input type=submit value=Check></form>\n<p>Educational detector trained on 32x32 CIFAKE images; not a forensic tool.</p>'

@app.get('/')
def index():
    return FORM

@app.get('/health')
def health():
    return jsonify(status='ok', threshold=detector.threshold, classes={'REAL': 0, 'FAKE': 1})

@app.post('/predict')
def predict():
    try:
        f = request.files.get('file')
        if f is None:
            raise InputError("No file uploaded. Send multipart field 'file'.", 400)
        data = f.read()
        res = detector.predict(data, f.filename or '')
        if request.form.get('ui'):
            return (result_page(res, data, f.filename), 200)
        return (jsonify(res), 200)
    except InputError as exc:
        if request.form.get('ui'):
            return (f"<!doctype html><title>Error</title><h2>Input rejected</h2><p style='color:#b00'>{html.escape(str(exc))}</p><p><a href='/'>Try another file</a></p>", exc.status)
        return (jsonify(error=str(exc)), exc.status)

def result_page(res, data, filename):
    conf = res['p_synthetic'] if res['label'] == 'FAKE' else 1 - res['p_synthetic']
    mime = 'image/png' if data[:4] == b'\x89PNG' else 'image/jpeg'
    img = base64.b64encode(data).decode()
    return f"""<!doctype html><title>Result</title>\n<h2>AI-generated image detector: result</h2>\n<p><img src="data:{mime};base64,{img}" width=160 style="image-rendering:pixelated;border:1px solid #999"><br>\n<small>{html.escape(filename or '')}</small></p>\n<p style="font-size:1.4em">Prediction: <b>{res['label']}</b> ({100 * conf:.1f}% confidence)</p>\n<p>P(synthetic) = {res['p_synthetic']:.4f} &middot; threshold {res['threshold']:.2f} &middot; CPU time {res['cpu_latency_ms']:.1f} ms</p>\n<p style="max-width:640px;color:#444">What this is for: a coursework demonstration of a small CNN trained on 32x32 CIFAKE\nimages (CIFAR-10 photos vs Stable Diffusion v1.4 images). It is not a forensic tool. Accuracy drops sharply on other\ngenerators, larger images and edited photos, so do not use the result to judge whether a real image is authentic.</p>\n<p><a href="/">Check another image</a></p>"""

@app.errorhandler(413)
def too_large(_):
    return (jsonify(error='File larger than 10 MB.'), 413)
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '5000')))

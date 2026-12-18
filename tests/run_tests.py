import io, json, platform, random, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / 'tests'))
torch.set_num_threads(1)
import app as flask_app
import notebook_reference as nb
client = flask_app.app.test_client()
LOGS = APP / 'logs'
LOGS.mkdir(exist_ok=True)
IMGS = sorted((p for p in (APP / 'tests' / 'images').rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}))

def post(data, name):
    return client.post('/predict', data={'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')

def cifake_val_sample(train_root, n_per_class=100):
    rng = random.Random(42)
    out = []
    for c in ['REAL', 'FAKE']:
        items = sorted((p for p in (Path(train_root) / c).iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}))
        rng.shuffle(items)
        val = items[:min(10000, len(items) // 5)]
        out += random.Random(99).sample(val, n_per_class)
    return out
summary = [f'Environment: Python {platform.python_version()}, torch {torch.__version__}, {platform.machine()}, torch threads = {torch.get_num_threads()}', '']
par_paths = list(IMGS)
if len(sys.argv) > 1:
    par_paths += cifake_val_sample(sys.argv[1])
net = nb.load_model()
ref = nb.notebook_scores(par_paths, net)
rows = []
for p, r in zip(par_paths, ref):
    js = post(Path(p).read_bytes(), Path(p).name).get_json()
    rows.append({'image': Path(p).name, 'notebook_p_synthetic': r, 'flask_p_synthetic': js['p_synthetic'], 'abs_diff': abs(r - js['p_synthetic']), 'notebook_label': 'FAKE' if r >= nb.THRESHOLD else 'REAL', 'flask_label': js['label']})
max_diff = max((r['abs_diff'] for r in rows))
label_agree = sum((r['notebook_label'] == r['flask_label'] for r in rows))
parity_pass = max_diff < 1e-05 and label_agree == len(rows)
json.dump({'tolerance': 1e-05, 'n': len(rows), 'max_abs_diff': max_diff, 'mean_abs_diff': statistics.fmean((r['abs_diff'] for r in rows)), 'label_agreement': f'{label_agree}/{len(rows)}', 'pass': parity_pass, 'notebook_path': 'batched DataLoader (batch 128), Cells 15/17/21', 'flask_path': 'single-image POST /predict', 'rows': rows}, open(LOGS / 'parity.json', 'w'), indent=2)
summary += [f"[1] PARITY  n={len(rows)}  max |notebook - flask| = {max_diff:.3e}  mean = {statistics.fmean((r['abs_diff'] for r in rows)):.3e}  labels agree {label_agree}/{len(rows)}  (tolerance 1e-5) -> {('PASS' if parity_pass else 'FAIL')}", '']
CIF = [p for p in IMGS if 'cifake_test' in p.parts]
EXT = [p for p in IMGS if 'external' in p.parts]
uns_inputs = [(p.name, p.read_bytes(), p.name.split('__')[0].upper(), 'external (Midjourney/real shoes)') for p in EXT]
uns_inputs += [(p.name, p.read_bytes(), p.name.split('__')[0].upper(), 'CIFAKE official test') for p in CIF]
im0 = Image.open(CIF[0]).convert('RGB')
lab0 = CIF[0].name.split('__')[0].upper()
b = io.BytesIO()
im0.resize((256, 256), Image.Resampling.BILINEAR).save(b, 'PNG')
uns_inputs.append((f'{CIF[0].stem}_upscaled256.png', b.getvalue(), lab0, 'CIFAKE test, transformed'))
im1 = Image.open(CIF[-1]).convert('RGB')
lab1 = CIF[-1].name.split('__')[0].upper()
b = io.BytesIO()
im1.save(b, 'JPEG', quality=60)
uns_inputs.append((f'{CIF[-1].stem}_jpeg_q60.jpg', b.getvalue(), lab1, 'CIFAKE test, transformed'))
uns = []
for name, data, lab, grp in uns_inputs:
    js = post(data, name).get_json()
    uns.append({'image': name, 'group': grp, 'true_label': lab, 'p_synthetic': js['p_synthetic'], 'label': js['label'], 'correct': js['label'] == lab, 'cpu_latency_ms': js['cpu_latency_ms']})
json.dump({'source': "6 external images (Kaggle 'Shoes Dataset: Real and AI-Generated Images', MIT; Midjourney vs real photos), 8 CIFAKE official test images (sealed in Milestone 2), 2 transformed variants", 'rows': uns}, open(LOGS / 'unseen.json', 'w'), indent=2)
summary.append('[2] UNSEEN INPUTS')
summary.append(f"    {'image':36s} {'group':34s} {'truth':5s} {'P(synth)':>9s} label  ok")
for u in uns:
    summary.append(f"    {u['image']:36s} {u['group']:34s} {u['true_label']:5s} {u['p_synthetic']:9.4f} {u['label']:5s}  {('Y' if u['correct'] else 'N')}")
for g in dict.fromkeys((u['group'] for u in uns)):
    gg = [u for u in uns if u['group'] == g]
    summary.append(f"    {g}: {sum((u['correct'] for u in gg))}/{len(gg)} correct")
summary.append('')

def png_bytes(w, h, mode='RGB'):
    b = io.BytesIO()
    Image.new(mode, (w, h)).save(b, 'PNG')
    return b.getvalue()

def gif_bytes():
    b = io.BytesIO()
    Image.new('RGB', (32, 32)).save(b, 'GIF')
    return b.getvalue()
good = CIF[0].read_bytes()
cases = [('text file (.txt)', lambda: post(b'hello world', 'notes.txt')), ('GIF file (.gif)', lambda: post(gif_bytes(), 'anim.gif')), ('random bytes named .png', lambda: post(bytes(range(256)) * 4, 'noise.png')), ('GIF bytes renamed .png', lambda: post(gif_bytes(), 'disguised.png')), ('PDF bytes renamed .jpg', lambda: post(b'%PDF-1.4\n' + b'0' * 200, 'doc.jpg')), ('zero-byte upload', lambda: post(b'', 'empty.png')), ('truncated JPEG', lambda: post(good[:len(good) // 3], 'trunc.jpg')), ('image too small (4x4)', lambda: post(png_bytes(4, 4), 'tiny.png')), ('file over 10 MB', lambda: post(b'\x89PNG' + b'0' * (11 * 1024 * 1024), 'big.png')), ('missing file field', lambda: client.post('/predict', data={}, content_type='multipart/form-data')), ('wrong field name', lambda: client.post('/predict', data={'image': (io.BytesIO(good), 'a.jpg')}, content_type='multipart/form-data')), ('JSON body instead of upload', lambda: client.post('/predict', json={'pixels': [1, 2, 3]}))]
inv = []
for name, fn in cases:
    r = fn()
    body = r.get_json(silent=True) or {}
    inv.append({'case': name, 'status': r.status_code, 'error': body.get('error'), 'rejected': r.status_code >= 400 and 'p_synthetic' not in body})
json.dump({'rows': inv}, open(LOGS / 'invalid.json', 'w'), indent=2)
summary.append('[3] INVALID INPUTS')
for i in inv:
    summary.append(f"    {i['case']:30s} HTTP {i['status']}  {('REJECTED' if i['rejected'] else 'ACCEPTED!')}  {i['error']}")
summary += [f"    rejected: {sum((i['rejected'] for i in inv))}/{len(inv)}", '']
N = 100
data, name = (CIF[0].read_bytes(), CIF[0].name)
for _ in range(5):
    post(data, name)
e2e, server = ([], [])
for _ in range(N):
    t0 = time.perf_counter()
    r = post(data, name)
    e2e.append((time.perf_counter() - t0) * 1000)
    server.append(r.get_json()['cpu_latency_ms'])
x = flask_app.detector.tf(Image.open(CIF[0]).convert('RGB')).unsqueeze(0)
fwd = []
with torch.no_grad():
    for _ in range(N):
        t0 = time.perf_counter()
        flask_app.detector.net(x)
        fwd.append((time.perf_counter() - t0) * 1000)

def st(v):
    return {'mean_ms': statistics.fmean(v), 'p50_ms': float(np.percentile(v, 50)), 'p95_ms': float(np.percentile(v, 95)), 'min_ms': min(v), 'max_ms': max(v)}
lat = {'calls': N, 'torch_threads': torch.get_num_threads(), 'image': name, 'cpu': platform.processor() or platform.machine(), 'end_to_end_flask_request': st(e2e), 'server_side_predict': st(server), 'cnn_forward_only': st(fwd)}
json.dump(lat, open(LOGS / 'latency.json', 'w'), indent=2)
summary.append(f'[4] CPU LATENCY  ({N} calls, 1 torch thread, 32x32 JPEG)')
for k in ('end_to_end_flask_request', 'server_side_predict', 'cnn_forward_only'):
    s = lat[k]
    summary.append(f"    {k:26s} mean {s['mean_ms']:7.3f} ms | p50 {s['p50_ms']:7.3f} | p95 {s['p95_ms']:7.3f}")
(LOGS / 'summary.txt').write_text('\n'.join(summary) + '\n')
print('\n'.join(summary))

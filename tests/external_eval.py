import io, json, sys
from pathlib import Path
import numpy as np, torch
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
torch.set_num_threads(1)
import app as flask_app
from sklearn.metrics import roc_auc_score
c = flask_app.app.test_client()
root = Path(sys.argv[1])
ys, ps = ([], [])
for sub in sorted((d for d in root.iterdir() if d.is_dir())):
    y = 0 if sub.name.lower() == 'real' else 1
    for f in sorted(sub.iterdir()):
        r = c.post('/predict', data={'file': (io.BytesIO(f.read_bytes()), f.name)}, content_type='multipart/form-data')
        if r.status_code == 200:
            ys.append(y)
            ps.append(r.get_json()['p_synthetic'])
ys, ps = (np.array(ys), np.array(ps))
pred = (ps >= 0.5).astype(int)
out = {'dataset': root.name, 'n': int(len(ys)), 'n_real': int((ys == 0).sum()), 'n_fake': int((ys == 1).sum()), 'accuracy': float((pred == ys).mean()), 'auroc': float(roc_auc_score(ys, ps)), 'real_flagged_fake_rate': float(pred[ys == 0].mean()), 'fake_recall': float(pred[ys == 1].mean()), 'mean_p_synthetic_real': float(ps[ys == 0].mean()), 'mean_p_synthetic_fake': float(ps[ys == 1].mean())}
json.dump(out, open(APP / 'logs/external_eval.json', 'w'), indent=2)
print(out)

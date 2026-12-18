from __future__ import annotations
import io
import json
import time
from pathlib import Path
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
ART = Path(__file__).resolve().parent / 'artefacts'
ALLOWED_EXT = {'.jpg', '.jpeg', '.png'}
ALLOWED_FMT = {'JPEG', 'PNG'}
MAX_PIXELS = 40000000

class InputError(ValueError):

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status

class SmallCNN(torch.nn.Module):

    def __init__(self, channels=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.features = torch.nn.Sequential(torch.nn.Conv2d(3, c1, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Conv2d(c1, c2, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Conv2d(c2, c3, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2))
        self.fc = torch.nn.Linear(c3 * 4 * 4, 2)

    def forward(self, x):
        return self.fc(self.features(x).reshape(x.size(0), -1))

class ImageDetector:

    def __init__(self, art=ART, num_threads=1):
        torch.set_num_threads(num_threads)
        self.cfg = json.loads((Path(art) / 'config.json').read_text())
        pp = self.cfg['preprocess']
        self.threshold = float(self.cfg.get('threshold', 0.5))
        self.tf = transforms.Compose([transforms.Resize(tuple(pp['resize']), interpolation=transforms.InterpolationMode.BILINEAR), transforms.ToTensor(), transforms.Normalize(pp['mean'], pp['std'])])
        ck = torch.load(Path(art) / 'best_resnet.pth', map_location='cpu', weights_only=True)
        self.net = SmallCNN()
        self.net.load_state_dict(ck['state_dict'])
        self.net.eval()

    def decode(self, data: bytes, filename: str | None):
        if filename is not None and Path(filename).suffix.lower() not in ALLOWED_EXT:
            raise InputError('Only .jpg, .jpeg or .png images are accepted.', 415)
        if not data:
            raise InputError('Uploaded file is empty (zero bytes).', 400)
        try:
            im = Image.open(io.BytesIO(data))
            fmt = im.format
            if fmt not in ALLOWED_FMT:
                raise InputError(f'Unsupported image format {fmt}.', 415)
            if im.width * im.height > MAX_PIXELS:
                raise InputError('Image too large.', 413)
            if min(im.width, im.height) < 8:
                raise InputError(f'Image too small ({im.width}x{im.height}); minimum side is 8 px.', 422)
            im.load()
        except InputError:
            raise
        except Image.DecompressionBombError:
            raise InputError('Image too large (decompression-bomb guard).', 413)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InputError(f'File is not a readable image ({type(exc).__name__}).', 415)
        return im.convert('RGB')

    def prob_fake(self, im: Image.Image) -> float:
        with torch.no_grad():
            return float(torch.softmax(self.net(self.tf(im).unsqueeze(0)), 1)[0, 1])

    def predict(self, data, filename=None):
        t0 = time.perf_counter()
        p = self.prob_fake(self.decode(data, filename))
        return {'p_synthetic': p, 'threshold': self.threshold, 'label': 'FAKE' if p >= self.threshold else 'REAL', 'cpu_latency_ms': round((time.perf_counter() - t0) * 1000, 3), 'note': 'Educational detector trained on 32x32 CIFAKE images; not a forensic tool.'}

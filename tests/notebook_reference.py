import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
ART = Path(__file__).resolve().parents[1] / 'artefacts'
CFG = json.loads((ART / 'config.json').read_text())
PREPROCESS = CFG['preprocess']
THRESHOLD = 0.5
device = torch.device('cpu')

def make_transform(mode='none'):
    ops = [transforms.Resize(tuple(PREPROCESS['resize']), interpolation=transforms.InterpolationMode.BILINEAR)]
    ops += [transforms.ToTensor(), transforms.Normalize(PREPROCESS['mean'], PREPROCESS['std'])]
    return transforms.Compose(ops)

class SmallCNN(torch.nn.Module):

    def __init__(self, channels=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.features = torch.nn.Sequential(torch.nn.Conv2d(3, c1, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Conv2d(c1, c2, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Conv2d(c2, c3, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2))
        self.fc = torch.nn.Linear(c3 * 4 * 4, 2)

    def forward(self, x):
        x = self.features(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)

class PathDataset(Dataset):

    def __init__(self, paths, transform):
        self.paths, self.transform = ([str(p) for p in paths], transform)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert('RGB'))
        return (x, 0)

def load_model():
    net = SmallCNN().to(device)
    net.load_state_dict(torch.load(ART / 'best_resnet.pth', map_location=device)['state_dict'])
    net.eval()
    return net

def notebook_scores(paths, net=None, batch_size=128):
    net = net or load_model()
    loader = DataLoader(PathDataset(paths, make_transform('none')), batch_size=batch_size, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.softmax(net(x.to(device)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(float).tolist()

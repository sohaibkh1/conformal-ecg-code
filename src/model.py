import numpy as np
import torch
import torch.nn as nn

N_LEADS = 12
N_STATEMENTS = 44
WINDOW = 250
EVAL_STRIDE = 125
RECORD_LENGTH = 1000


class ConcatPool1d(nn.Module):
    def forward(self, x):
        return torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)


class BasicBlock1d(nn.Module):
    def __init__(self, n_in, n_out, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(n_in, n_out, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(n_out)
        self.conv2 = nn.Conv1d(n_out, n_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(n_out)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or n_in != n_out:
            self.downsample = nn.Sequential(nn.Conv1d(n_in, n_out, 1, stride=stride, bias=False),
                                            nn.BatchNorm1d(n_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


def initialise(module):
    if isinstance(module, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, nn.BatchNorm1d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)


def build_model(dropout=0.5, n_statements=N_STATEMENTS, n_leads=N_LEADS):
    """resnet1d_wang as configured in the PTB-XL benchmark; outputs logits."""
    width = 128
    net = nn.Sequential(
        nn.Conv1d(n_leads, width, 7, stride=1, padding=3, bias=False),
        nn.BatchNorm1d(width), nn.ReLU(inplace=True),
        BasicBlock1d(width, width, 1), BasicBlock1d(width, width, 2), BasicBlock1d(width, width, 2),
        nn.Sequential(
            ConcatPool1d(),
            nn.BatchNorm1d(2 * width), nn.Dropout(dropout / 2), nn.Linear(2 * width, 128), nn.ReLU(inplace=True),
            nn.BatchNorm1d(128), nn.Dropout(dropout), nn.Linear(128, n_statements),
        ),
    )
    net.apply(initialise)
    return net


def standardise(signals, rows, mean, sd, device):
    """Rows of the signal array as a float32 tensor (records, leads, time) on the device."""
    x = np.asarray(signals[rows], dtype=np.float32)
    x = (x - mean) / sd
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1))).to(device)


@torch.no_grad()
def predict(net, x, batch=512):
    """Sigmoid scores per record: the maximum over seven overlapping windows."""
    net.eval()
    starts = range(0, RECORD_LENGTH - WINDOW + 1, EVAL_STRIDE)
    out = []
    for i in range(0, x.shape[0], batch):
        records = x[i:i + batch]
        scores = torch.stack([torch.sigmoid(net(records[:, :, s:s + WINDOW])) for s in starts])
        out.append(scores.amax(dim=0).float().cpu())
    return torch.cat(out).numpy()


def load_model(path, device):
    """The trained network with the mean and SD its inputs are standardised by."""
    saved = torch.load(path, map_location="cpu")
    net = build_model(saved["dropout"])
    net.load_state_dict(saved["model"])
    return net.to(device), saved["mean"], saved["sd"]

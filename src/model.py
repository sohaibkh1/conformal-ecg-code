# PyTorch ports of two networks from the PTB-XL benchmark's code (Strodthoff et al. 2021,
# github.com/helme/ecg_ptbxl_benchmarking, commit cdbf4e66), resnet1d_wang from models/resnet1d.py and
# xresnet1d101 from models/xresnet1d.py, built as its fastai_model builds them
import sys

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


def conv_layer(n_in, n_out, kernel, stride=1, activation=True):
    layers = [nn.Conv1d(n_in, n_out, kernel, stride=stride, padding=(kernel - 1) // 2, bias=False),
              nn.BatchNorm1d(n_out)]
    if activation:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    """Bottleneck block of xresnet1d: 1x1, kernel 5 with the stride, 1x1, four times wider at the output."""

    def __init__(self, n_in, n_out, stride, kernel=5, expansion=4):
        super().__init__()
        hidden = n_out
        n_out, n_in = n_out * expansion, n_in * expansion
        self.convs = nn.Sequential(conv_layer(n_in, hidden, 1), conv_layer(hidden, hidden, kernel, stride),
                                   conv_layer(hidden, n_out, 1, activation=False))
        shortcut = []
        if n_in != n_out:
            shortcut.append(conv_layer(n_in, n_out, 1, activation=False))
        if stride != 1:
            shortcut.insert(0, nn.AvgPool1d(2, ceil_mode=True))
        self.idpath = nn.Sequential(*shortcut)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


def head(width, dropout, n_statements):
    return nn.Sequential(
        ConcatPool1d(),
        nn.BatchNorm1d(2 * width), nn.Dropout(dropout / 2), nn.Linear(2 * width, 128), nn.ReLU(inplace=True),
        nn.BatchNorm1d(128), nn.Dropout(dropout), nn.Linear(128, n_statements),
    )


def resnet1d_wang(dropout, n_statements, n_leads):
    width = 128
    return nn.Sequential(
        nn.Conv1d(n_leads, width, 7, stride=1, padding=3, bias=False),
        nn.BatchNorm1d(width), nn.ReLU(inplace=True),
        BasicBlock1d(width, width, 1), BasicBlock1d(width, width, 2), BasicBlock1d(width, width, 2),
        head(width, dropout, n_statements),
    )


def xresnet1d101(dropout, n_statements, n_leads):
    stem = [conv_layer(n_leads, 32, 5, 2), conv_layer(32, 32, 5), conv_layer(32, 64, 5),
            nn.MaxPool1d(3, stride=2, padding=1)]
    sizes = [64 // 4, 64, 64, 64, 64]
    blocks = []
    for i, n_blocks in enumerate([3, 4, 23, 3]):
        for j in range(n_blocks):
            blocks.append(ResBlock(sizes[i] if j == 0 else sizes[i + 1], sizes[i + 1],
                                   stride=(1 if i == 0 else 2) if j == 0 else 1))
    return nn.Sequential(*stem, *blocks, head(64 * 4, dropout, n_statements))


# both networks as configured in the PTB-XL benchmark; the project uses resnet1d_wang
ARCHITECTURES = {"resnet1d_wang": resnet1d_wang, "xresnet1d101": xresnet1d101}


def build_model(dropout=0.5, n_statements=N_STATEMENTS, n_leads=N_LEADS, arch="resnet1d_wang"):
    """The network with benchmark initialisation; outputs logits."""
    net = ARCHITECTURES[arch](dropout, n_statements, n_leads)
    net.apply(initialise)
    return net


def count_params(net):
    return sum(p.numel() for p in net.parameters())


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


def gpu_device(allow_cpu=None):
    """The GPU; the CPU only when a script's --allow-cpu is set."""
    # the saved fits and scores come from a GPU, and a CPU gives slightly different numbers
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    hint = "" if allow_cpu is None else ", or pass --allow-cpu to check the code runs on the CPU"
    sys.exit(f"no GPU found: submit the job script to the cluster{hint}")


def load_model(path, device):
    """The trained network with the mean and SD its inputs are standardised by."""
    saved = torch.load(path, map_location="cpu")
    net = build_model(saved["dropout"])
    net.load_state_dict(saved["model"])
    return net.to(device), saved["mean"], saved["sd"]

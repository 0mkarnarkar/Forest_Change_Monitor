import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize(x, stats):
    mean = np.asarray(stats["mean"], "float32")[:, None, None]
    std = np.asarray(stats["std"], "float32")[:, None, None]
    return ((x - mean) / std).astype("float32")


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.b(x)


class Encoder(nn.Module):
    def __init__(self, in_ch, chs):
        super().__init__()
        self.blocks = nn.ModuleList([ConvBlock(in_ch if i == 0 else chs[i - 1], c) for i, c in enumerate(chs)])

    def forward(self, x):
        feats = []
        for i, b in enumerate(self.blocks):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = b(x)
            feats.append(x)
        return feats


class ChannelAttention(nn.Module):
    """CBAM channel attention using shared MLP over pooled spatial statistics."""

    def __init__(self, ch, ratio=8):
        super().__init__()
        mid = max(1, ch // ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        self.act = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * self.act(avg_out + max_out)


class SpatialAttention(nn.Module):
    """CBAM spatial attention producing a normalized [0, 1] spatial focus map."""

    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        pooled = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        attn = self.act(self.conv(pooled))
        return x * attn, attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, ch, ratio=8, k=7):
        super().__init__()
        self.ca = ChannelAttention(ch, ratio=ratio)
        self.sa = SpatialAttention(k=k)

    def forward(self, x):
        return self.sa(self.ca(x))


class AttentionGate(nn.Module):
    """Additive Attention U-Net gate filtering decoder skip connections."""

    def __init__(self, g_ch, x_ch):
        super().__init__()
        inter = max(1, x_ch // 2)
        self.w_g = nn.Sequential(nn.Conv2d(g_ch, inter, 1, bias=False), nn.BatchNorm2d(inter))
        self.w_x = nn.Sequential(nn.Conv2d(x_ch, inter, 1, bias=False), nn.BatchNorm2d(inter))
        self.psi = nn.Sequential(nn.Conv2d(inter, 1, 1, bias=True), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        alpha = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * alpha, alpha


class SiameseUNet(nn.Module):
    """Shared-weight encoder on both dates; at every level the two feature maps are fused as
    conv1x1([f1, f2, |f1-f2|]); optional CBAM + decoder Attention Gates highlight forest change.
    Input H and W must be divisible by 2**(depth-1) = 16."""

    def __init__(self, in_ch=4, base=32, depth=5, use_attention=False):
        super().__init__()
        self.use_attention = bool(use_attention)
        self.last_attention = None
        chs = [base * 2 ** i for i in range(depth)]
        self.enc = Encoder(in_ch, chs)
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(3 * c, c, 1, bias=False), nn.BatchNorm2d(c),
                                                 nn.ReLU(inplace=True)) for c in chs])
        if self.use_attention:
            self.cbam = nn.ModuleList([CBAM(c) for c in chs])
            self.att_gates = nn.ModuleList([AttentionGate(chs[i], chs[i]) for i in range(depth - 1)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in range(depth - 1)])
        self.decs = nn.ModuleList([ConvBlock(2 * chs[i], chs[i]) for i in range(depth - 1)])
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x1, x2):
        f1, f2 = self.enc(x1), self.enc(x2)
        fused = [fu(torch.cat([a, b, (a - b).abs()], 1)) for fu, a, b in zip(self.fuse, f1, f2)]
        sp_maps = None
        if self.use_attention:
            fused_att = []
            sp_maps = []
            for cb, f in zip(self.cbam, fused):
                fa, sp = cb(f)
                fused_att.append(fa)
                sp_maps.append(sp)
            fused = fused_att
        x = fused[-1]
        top_gate = None
        for i in reversed(range(len(self.ups))):
            x = self.ups[i](x)
            skip = fused[i]
            if self.use_attention:
                skip, gate_map = self.att_gates[i](x, skip)
                if i == 0:
                    top_gate = gate_map
            x = self.decs[i](torch.cat([x, skip], 1))
        if self.use_attention and sp_maps is not None and top_gate is not None:
            self.last_attention = (0.5 * sp_maps[0] + 0.5 * top_gate).detach()
        else:
            self.last_attention = None
        return self.head(x)


def pick_device(device=None):
    """Select the requested device, or the best available free accelerator (CUDA -> Apple MPS -> CPU)."""
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck["model"]
    has_attn = bool(ck.get("attention", any(k.startswith(("cbam.", "att_gates.")) for k in sd)))
    m = SiameseUNet(base=ck.get("base", 32), use_attention=has_attn)
    m.load_state_dict(sd)
    return m.to(device).eval(), ck["stats"], ck.get("threshold", 0.5)


@torch.no_grad()
def predict_prob_and_attention(model, stats, t1, t2, device="cpu"):
    """t1, t2: (4,H,W) reflectance -> ((H,W) loss prob, (H,W) attention map or None)."""
    a = torch.from_numpy(normalize(t1, stats))[None].to(device)
    b = torch.from_numpy(normalize(t2, stats))[None].to(device)
    prob = torch.sigmoid(model(a, b))[0, 0].float().cpu().numpy()
    att_t = getattr(model, "last_attention", None)
    attn = att_t[0, 0].float().cpu().numpy() if att_t is not None else None
    return prob, attn


@torch.no_grad()
def predict_prob(model, stats, t1, t2, device="cpu"):
    """t1, t2: (4,H,W) reflectance -> (H,W) loss probability."""
    prob, _ = predict_prob_and_attention(model, stats, t1, t2, device)
    return prob

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Conv + BN + SiLU
# -----------------------------
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU() if act else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# -----------------------------
# C2f Block (YOLOv8 기본 블록)
# -----------------------------
class C2f(nn.Module):
    def __init__(self, in_ch, out_ch, n=1, shortcut=True, expansion=0.5):
        super().__init__()
        c_ = int(out_ch * expansion)
        self.cv1 = ConvBNAct(in_ch, c_, 1, 1)
        self.m = nn.ModuleList([ConvBNAct(c_, c_) for _ in range(n)])
        self.cv2 = ConvBNAct((n + 1) * c_, out_ch, 1, 1)
        self.shortcut = shortcut

    def forward(self, x):
        y = [self.cv1(x)]
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))

# -----------------------------
# Backbone
# -----------------------------
class YOLOv8Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct(3, 64, 3, 2)
        self.stage1 = C2f(64, 128, n=3)
        self.stage2 = C2f(128, 256, n=6)
        self.stage3 = C2f(256, 512, n=6)
        self.stage4 = C2f(512, 1024, n=3)
        self.down1 = ConvBNAct(128, 128, 3, 2)
        self.down2 = ConvBNAct(256, 256, 3, 2)
        self.down3 = ConvBNAct(512, 512, 3, 2)
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        f1 = self.down1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(self.down2(f2))
        f4 = self.stage4(self.down3(f3))
        return [f2, f3, f4]  # [80x80, 40x40, 20x20]

# -----------------------------
# Neck (FPN/PAN)
# -----------------------------
class YOLOv8Neck(nn.Module):
    def __init__(self, chs=[256, 512, 1024]):
        super().__init__()
        self.reduce1 = ConvBNAct(chs[2], 512, 1, 1)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce2 = ConvBNAct(chs[1], 512, 1, 1)
        self.c2f1 = C2f(1024, 512, n=3)

        self.reduce3 = ConvBNAct(512, 256, 1, 1)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce4 = ConvBNAct(chs[0], 256, 1, 1)
        self.c2f2 = C2f(512, 256, n=3)

    def forward(self, feats):
        f2, f3, f4 = feats
        x = self.up1(self.reduce1(f4))
        x = torch.cat([x, self.reduce2(f3)], dim=1)
        x = self.c2f1(x)

        y = self.up2(self.reduce3(x))
        y = torch.cat([y, self.reduce4(f2)], dim=1)
        p3 = self.c2f2(y)
        return [p3, x, f4]  # 3 scale features

# -----------------------------
# Head (Anchor-free)
# -----------------------------
class YOLOv8Head(nn.Module):
    def __init__(self, num_classes=11, in_ch=[256, 512, 1024]):
        super().__init__()
        self.detect_layers = nn.ModuleList([
            nn.Conv2d(c, num_classes + 5, 1) for c in in_ch  # [x,y,w,h,obj]+classes
        ])
    def forward(self, feats):
        outputs = []
        for f, layer in zip(feats, self.detect_layers):
            outputs.append(layer(f))
        return outputs

# -----------------------------
# Full Model
# -----------------------------
class YOLOv8(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.backbone = YOLOv8Backbone()
        self.neck = YOLOv8Neck()
        self.head = YOLOv8Head(num_classes)
    def forward(self, x):
        feats = self.backbone(x)
        feats = self.neck(feats)
        outs = self.head(feats)
        return outs
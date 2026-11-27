"""Wrist-camera perception net for the code-as-policy rehearsal (shared by Modal training and the Isaac eval).

Input: one wrist RGB image (uint8, NHWC, 224x224) + 2 proprio scalars (TCP height above the table [m], gripper
opening 0..1). Output (14): part visible logit, part position (3, gripper frame G, units of 10 cm), part yaw
(cos 4psi, sin 4psi), the same 6 for the pocket, seated logit, in-hand logit.

Gripper frame G: origin at the TCP, z = world up, x = the gripper closing axis projected on the table plane.
ResNet-18 (ImageNet init) trunk -> 1x1 conv to 64 channels -> flatten 7x7 (keeps the spatial layout) -> MLP.
"""
import torch
import torch.nn as nn

NOUT = 14
I_PV, I_PP, I_PC, I_KV, I_KP, I_KC, I_SEAT, I_HAND = 0, slice(1, 4), slice(4, 6), 6, slice(7, 10), slice(10, 12), 12, 13
POS_SCALE = 0.1  # network units -> metres


class CapNet(nn.Module):
    def __init__(self, pretrained: bool = False, img: int = 224):
        super().__init__()
        import torchvision

        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.trunk = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        g = img // 32
        self.red = nn.Sequential(nn.Conv2d(512, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(64 * g * g + 2, 512), nn.ReLU(inplace=True), nn.Linear(512, 512),
                                  nn.ReLU(inplace=True), nn.Linear(512, NOUT))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, img_nhwc_u8: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        x = img_nhwc_u8.permute(0, 3, 1, 2).float()
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        f = self.red(self.trunk(x)).flatten(1)
        a = torch.stack([aux[:, 0] * 5.0, aux[:, 1]], -1)  # TCP height ~0..0.6 m -> ~0..3
        return self.head(torch.cat([f, a], 1))


def decode(out: torch.Tensor) -> dict:
    """Network output -> metric estimates (positions in metres in frame G, yaw psi in rad mod 90 deg)."""
    pc, kc = out[:, I_PC], out[:, I_KC]
    return dict(part_vis=torch.sigmoid(out[:, I_PV]), part_p=out[:, I_PP] * POS_SCALE,
                part_psi=torch.atan2(pc[:, 1], pc[:, 0]) / 4,
                pocket_vis=torch.sigmoid(out[:, I_KV]), pocket_p=out[:, I_KP] * POS_SCALE,
                pocket_psi=torch.atan2(kc[:, 1], kc[:, 0]) / 4,
                seated=torch.sigmoid(out[:, I_SEAT]), in_hand=torch.sigmoid(out[:, I_HAND]))

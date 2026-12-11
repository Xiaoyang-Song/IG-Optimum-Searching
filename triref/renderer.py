"""Procedural 64x64 component renderer G(theta) for Experiment III (PDF Sec. 9.3).

Latent variables (all tensors of shape (n,), except the bank ids):
  geometry    cx, cy (component centre), a (radius)
  illumination gain, ill_s (gradient strength), ill_th (gradient direction)
  texture     tex_amp, tex_id (index into a bank of smooth random fields)
  background  bg (level), bright (mode flag 0/1)
  crack       ck_on, ck_px, ck_py (centre), ck_phi (angle), ck_len, ck_w (width), ck_k (contrast)
  pore        po_on, po_px, po_py, po_r (radius), po_k (contrast)
  sensor      noise_id (index into a bank of white-noise fields), noise_sd

Rendering is differentiable in every continuous latent, and the same latents reproduce the
same image (texture and sensor noise come from fixed banks), so latent edits are exact
counterfactuals.  Exact defect masks are returned with every render.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

H = W = 64
CLASSES = ["acceptable", "crack", "pore"]
NUISANCE_KEYS = ["cx", "cy", "a", "gain", "ill_s", "ill_th", "tex_amp", "tex_id", "bg", "bright",
                 "noise_id", "noise_sd"]


class Renderer:
    def __init__(self, device, bank=1024, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.device = device
        wn = torch.randn(bank, 1, H, W, generator=g)
        k = torch.arange(-7, 8, dtype=torch.float32)
        k = torch.exp(-k ** 2 / (2 * 2.5 ** 2))
        k = k / k.sum()
        tex = F.conv2d(F.pad(wn, (7, 7, 0, 0), mode="circular"), k.view(1, 1, 1, -1))
        tex = F.conv2d(F.pad(tex, (0, 0, 7, 7), mode="circular"), k.view(1, 1, -1, 1))
        self.tex_bank = (tex / tex.std(dim=(1, 2, 3), keepdim=True)).squeeze(1).to(device)
        self.noise_bank = torch.randn(bank, H, W, generator=g).to(device)
        self.bank = bank
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                                indexing="ij")
        self.yy = yy.to(device)
        self.xx = xx.to(device)

    # ------------------------------------------------------------------------------------
    def sample(self, n, cls, bright, gen):
        """cls: (n,) long in {0,1,2}; bright: (n,) float {0,1}."""
        dev = self.device
        U = lambda a, b: a + (b - a) * torch.rand(n, generator=gen, device=dev)
        N = lambda: torch.randn(n, generator=gen, device=dev)
        z = {}
        z["cx"] = (32 + 3 * N()).clamp(24, 40)
        z["cy"] = (32 + 3 * N()).clamp(24, 40)
        z["a"] = (20 + 1.5 * N()).clamp(16, 24)
        z["gain"] = (1 + 0.1 * N()).clamp(0.7, 1.3)
        z["ill_s"] = U(0.0, 0.2)
        z["ill_th"] = U(0, 2 * math.pi)
        z["tex_amp"] = U(0.02, 0.06)
        z["tex_id"] = torch.randint(self.bank, (n,), generator=gen, device=dev)
        z["bright"] = bright.float()
        z["bg"] = torch.where(bright > 0.5, U(0.30, 0.45), U(0.05, 0.20))
        z["noise_id"] = torch.randint(self.bank, (n,), generator=gen, device=dev)
        z["noise_sd"] = torch.full((n,), 0.02, device=dev)
        # defect location inside the component
        rad = torch.sqrt(torch.rand(n, generator=gen, device=dev)) * (z["a"] - 14).clamp_min(1)
        ang = U(0, 2 * math.pi)
        px, py = z["cx"] + rad * torch.cos(ang), z["cy"] + rad * torch.sin(ang)
        z["ck_on"] = (cls == 1).float()
        z["ck_px"], z["ck_py"] = px, py
        z["ck_phi"] = U(0, math.pi)
        z["ck_len"] = U(10, 20)
        z["ck_w"] = U(0.7, 1.3)
        z["ck_k"] = U(0.08, 0.5)
        z["po_on"] = (cls == 2).float()
        z["po_px"], z["po_py"] = px.clone(), py.clone()
        z["po_r"] = U(2.0, 4.0)
        z["po_k"] = U(0.08, 0.5)
        z["cls"] = cls.clone()
        return z

    @staticmethod
    def index(z, idx):
        return {k: v[idx] for k, v in z.items()}

    @staticmethod
    def cat(zs):
        return {k: torch.cat([z[k] for z in zs]) for k in zs[0]}

    @staticmethod
    def copy(z):
        return {k: v.clone() for k, v in z.items()}

    # ------------------------------------------------------------------------------------
    def render(self, z, with_masks=False):
        v = lambda k: z[k].view(-1, 1, 1)
        xx, yy = self.xx[None], self.yy[None]
        rr = torch.sqrt((xx - v("cx")) ** 2 + (yy - v("cy")) ** 2 + 1e-6)
        comp = torch.sigmoid((v("a") - rr) / 0.8)
        illum = v("gain") * (1 + v("ill_s") * ((xx - 32) * torch.cos(v("ill_th")) + (yy - 32) * torch.sin(v("ill_th"))) / 32)
        tex = self.tex_bank[z["tex_id"]] * v("tex_amp")
        body = 0.6 * illum + tex
        back = v("bg") * v("gain")
        img = back * (1 - comp) + body * comp
        # crack: dark line segment with Gaussian cross-section
        ux, uy = torch.cos(v("ck_phi")), torch.sin(v("ck_phi"))
        dx, dy = xx - v("ck_px"), yy - v("ck_py")
        t = (dx * ux + dy * uy).clamp(-v("ck_len") / 2, v("ck_len") / 2)
        dseg = torch.sqrt((dx - t * ux) ** 2 + (dy - t * uy) ** 2 + 1e-6)
        crack = v("ck_on") * v("ck_k") * torch.exp(-dseg ** 2 / (2 * v("ck_w") ** 2)) * comp
        # pore: dark disk with soft edge
        dp = torch.sqrt((xx - v("po_px")) ** 2 + (yy - v("po_py")) ** 2 + 1e-6)
        pore = v("po_on") * v("po_k") * torch.sigmoid((v("po_r") - dp) / 0.4) * comp
        img = img * (1 - crack) * (1 - pore)
        img = img + v("noise_sd") * self.noise_bank[z["noise_id"]]
        img = img.unsqueeze(1)
        if not with_masks:
            return img
        masks = dict(
            crack=((dseg <= 2 * v("ck_w") + 0.5) & (comp > 0.5) & (v("ck_on") > 0.5)),
            pore=((dp <= v("po_r") + 1.0) & (comp > 0.5) & (v("po_on") > 0.5)),
            component=comp > 0.5,
            background=comp <= 0.5,
        )
        masks["defect"] = masks["crack"] | masks["pore"]
        return img, masks

    # ------------------------------------------------------------------------------------
    def nuisance_vector(self, z):
        """Continuous nuisance descriptors used for soft contextual matching."""
        return torch.stack([z["cx"], z["cy"], z["a"], z["gain"], z["ill_s"] * torch.cos(z["ill_th"]),
                            z["ill_s"] * torch.sin(z["ill_th"]), z["bg"]], 1)


NUISANCE_BANDWIDTH = [1.5, 1.5, 1.5, 0.06, 0.05, 0.05, 0.03]

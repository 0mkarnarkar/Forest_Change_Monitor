"""PLUG YOUR TRAINED CLOUD-REMOVAL MODELS IN HERE (U-Net / TCF-VQGAN).

The pipeline calls:   model = load();   clear = predict(model, s2, s1)

  s2 : float32 (13, H, W)  Sentinel-2 L1C reflectance, 0-1, band order = config.S2_BANDS_ALL
  s1 : float32 (2,  H, W)  Sentinel-1 VV, VH in dB (raw from GEE, NOT yet scaled)
  return: float32 (13, H, W) cloud-free reflectance in the SAME scale as s2

Inside, apply EXACTLY the pre-processing you used when training on SEN12MS-CR
(e.g. S1 clip to [-25, 0] dB then rescale, S2 clip/scale), run the network, then undo the output scaling.
H, W are 288 in the pipeline (256 + 2*PAD); pad to your model's required multiple if needed.
"""


def load():
    raise NotImplementedError("Load your U-Net / TCF-VQGAN weights here and return the model(s).")


def predict(model, s2, s1):
    raise NotImplementedError("Run your cloud-removal model and return a (13,H,W) array.")

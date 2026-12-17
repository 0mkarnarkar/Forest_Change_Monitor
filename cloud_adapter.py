import numpy as np
import config as C


class CloudRemover:
    """mode='custom'  -> uses my_cloud_model.py (your trained models)
       mode='identity'-> passes the cloudy image through untouched (baseline / ablation / offline demo)"""

    def __init__(self, mode="custom"):
        self.mode = mode
        if mode == "custom":
            import my_cloud_model
            self.mod = my_cloud_model
            self.model = my_cloud_model.load()

    def __call__(self, s2, s1):
        """(13,H,W) + (2,H,W) -> (4,H,W) clear B2,B3,B4,B8 reflectance."""
        s1 = np.nan_to_num(s1, nan=-25.0)
        out = s2 if self.mode == "identity" else self.mod.predict(self.model, s2, s1)
        return np.asarray(out, dtype="float32")[C.S2_USE_IDX]


def custom_available():
    """True once my_cloud_model.load() has been implemented and works."""
    try:
        import my_cloud_model
        my_cloud_model.load()
        return True
    except NotImplementedError:
        return False
    except Exception as e:  # implemented but broken: tell the user instead of silently falling back
        raise RuntimeError(f"my_cloud_model.load() failed: {e}") from e

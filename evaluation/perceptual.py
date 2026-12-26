"""在重光照缓存上按原 P2 的全图口径计算 SSIM 和 LPIPS。"""

import json
from pathlib import Path
import sys
import numpy as np


def measure(out):
    import torch
    from utils.loss_utils import ssim
    from lpipsPyTorch.modules.lpips import LPIPS

    model = LPIPS(net_type="vgg", version="0.1").cuda().eval()
    results = {}
    for name in ("R1_hdr_warm", "R5_point_fixed"):
        values = []
        with torch.no_grad():
            for path in sorted((out / "relight").glob(name + "_*.npz")):
                with np.load(path) as frame:
                    x, y = [
                        torch.from_numpy(frame[k].transpose(2, 0, 1)).cuda()
                        for k in ("render", "target")
                    ]
                values.append([float(ssim(x, y)), float(model(x, y))])
        if len(values) != 15:
            raise ValueError(name)
        results[name] = dict(zip(("ssim", "lpips"), np.mean(values, axis=0).tolist()))
    (out / "perceptual.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(arg, measure(Path(arg)), flush=True)

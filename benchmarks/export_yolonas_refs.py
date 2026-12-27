"""Export the official YOLO-NAS and YOLO-NAS-Pose checkpoints to ONNX with every block fused. Needs the libreyolo repo on PYTHONPATH."""
import sys, onnx, torch, hashlib
from pathlib import Path
from libreyolo.models.yolonas.model import LibreYOLONAS as M
from libreyolo.export.exporter import _fused_yolonas_copy, _YOLONASExportWrapper
import urllib.request
out = Path("nas"); out.mkdir(exist_ok=True)
for task, sizes in (("", "sml"), ("-pose", "nsml")):
    for s in sizes:
        url = M.get_download_url(f"LibreYOLONAS{s}{task}.pt"); f = out / Path(url).name
        if not f.exists():
            urllib.request.urlretrieve(url, f)
            M.verify_downloaded_file(str(f), url)
        m = M(str(f), size=s, device="cpu", **({"task": "pose"} if task else {}))
        net = _YOLONASExportWrapper(_fused_yolonas_copy(m.model)).eval()
        x = torch.rand(1, 3, 640, 640)
        ref = [t for t in _YOLONASExportWrapper(m.model.eval())(x)]
        fu = [t for t in net(x)]
        err = max((a - b).abs().max().item() for a, b in zip(ref[:2], fu[:2]))
        op = out / f"ref_yolonas{s}{task.replace('-', '_')}.onnx"
        torch.onnx.export(net, x, str(op), opset_version=17, dynamo=False, do_constant_folding=True)
        g = onnx.load(str(op)).graph
        n = sum(p.numel() for p in net.parameters() )
        live = sum(int(torch.tensor(i.dims).prod()) for i in g.initializer if len(i.dims) > 0)
        print(op.name, f"fused params {live/1e6:.2f}M", "fuse err", f"{err:.4g}", "identity", sum(k.op_type == "Identity" for k in g.node),
              "BN", sum(k.op_type == "BatchNormalization" for k in g.node), [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in g.output], flush=True)

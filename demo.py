"""Serve a local browser demo using the three submitted trained weights."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from threading import Lock
import webbrowser

import numpy as np
from PIL import Image, ImageOps
import torch

from evaluate import SCENARIOS, perturb
from pet_data import CLASSES, SIZE, resize
from pet_models import load_checkpoint
from train import MEAN, STD, ROOT, center, norm

MODELS = {"教师 ResNet-18": ("teacher", "teacher_s71"),
          "普通学生": ("student", "ce_s17"),
          "仅输出蒸馏": ("student", "logit_s17"),
          "双蒸馏学生": ("student", "joint_s17")}
LABELS_ZH = ("阿比西尼亚猫","美国斗牛犬","美国比特斗牛梗","巴吉度猎犬","比格犬","孟加拉猫","伯曼猫",
             "孟买猫","拳师犬","英国短毛猫","吉娃娃","埃及猫","英国可卡犬","英国塞特犬","德国短毛指示犬",
             "大白熊犬","哈瓦那犬","日本狆","荷兰毛狮犬","兰波格犬","缅因猫","迷你杜宾犬","纽芬兰犬",
             "波斯猫","博美犬","巴哥犬","布偶猫","俄罗斯蓝猫","圣伯纳犬","萨摩耶犬","苏格兰梗",
             "柴犬","暹罗猫","斯芬克斯猫","斯塔福郡斗牛梗","软毛麦色梗","约克夏梗")
LIMIT = 5_000_000


class Demo:
    def __init__(self, results):
        self.results = results
        self.examples = {case["case"]: case for case in json.loads(
            (results / "evaluation.json").read_text(encoding="utf-8"))["cases"]}
        additional = results / "extended_cases.json"
        if additional.is_file():
            self.examples.update({
                row["case"]: {"file": row["file"], "image_id": row["image_id"],
                              "label": row["labels"]}
                for row in json.loads(additional.read_text(encoding="utf-8"))
            })
        self.models = {label: load_checkpoint(role, results / "runs" / name / "weights.pt")
                       for label, (role, name) in MODELS.items()}
        self.lock = Lock()

    @torch.inference_mode()
    def predict(self, dat, scenario, is_official_example=False):
        with Image.open(io.BytesIO(dat)) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("图片请控制在 2400 万像素以内。")
            if is_official_example:
                prepared = ImageOps.exif_transpose(image).convert("RGB")
                if prepared.size != (SIZE, SIZE):
                    raise ValueError("示例尺寸不正确。")
            else:
                prepared = resize(image)
            arr = torch.from_numpy(np.array(prepared))[None]
        original = arr if is_official_example else center(arr)
        x = perturb(norm(original), scenario)
        display = x * x.new_tensor(STD)[None, :, None, None] + x.new_tensor(MEAN)[None, :, None, None]
        rgb = display[0].permute(1, 2, 0).mul(255).clamp(0, 255).round().byte().numpy()
        img_bytes = io.BytesIO()
        Image.fromarray(rgb).save(img_bytes, "PNG")
        out = {}
        with self.lock:
            for label, model in self.models.items():
                values, indices = model(x).softmax(1)[0].topk(3)
                out[label] = [dict(breed=LABELS_ZH[i], code=CLASSES[i], prob=p)
                              for p, i in zip(values.tolist(), indices.tolist())]
        return {"predictions": out, "image": base64.b64encode(img_bytes.getvalue()).decode("ascii")}


def handler(demo):
    class Handler(BaseHTTPRequestHandler):
        def response(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def json(self, data, status=200):
            self.response(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):
            if self.path == "/":
                self.response((ROOT / "demo.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/examples":
                self.json([{"case": name, "id": item["image_id"],
                            "label": LABELS_ZH[CLASSES.index(item["label"])]}
                           for name, item in demo.examples.items()])
            elif self.path.startswith("/example/"):
                name = self.path.removeprefix("/example/")
                if name not in demo.examples:
                    return self.send_error(404)
                file = demo.results / "examples" / demo.examples[name]["file"]
                self.response(file.read_bytes(), "image/png")
            else:
                self.send_error(404)

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            try:
                if len(parts) == 3 and parts[0] == "predict-example" and parts[1] in SCENARIOS and parts[2] in demo.examples:
                    file = demo.results / "examples" / demo.examples[parts[2]]["file"]
                    self.json(demo.predict(file.read_bytes(), parts[1], is_official_example=True))
                elif len(parts) == 2 and parts[0] == "predict" and parts[1] in SCENARIOS:
                    n = int(self.headers.get("Content-Length", "0"))
                    if not 0 < n <= LIMIT:
                        raise ValueError("图片大小需在 5 MB 以内。")
                    self.json(demo.predict(self.rfile.read(n), parts[1]))
                else:
                    self.send_error(404)
            except (OSError, Image.DecompressionBombError):
                self.json({"error": "无法读取这张图片。"}, 400)
            except ValueError as exc:
                self.json({"error": str(exc)}, 400)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(Demo(args.results))) as http:
        url = f"http://127.0.0.1:{http.server_port}"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

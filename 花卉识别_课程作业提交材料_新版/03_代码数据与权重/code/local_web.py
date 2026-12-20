"""FPF-Net 本地网页：seed11 单图识别与固定134张测试集完整检测。"""
from __future__ import annotations

import argparse
import base64
import binascii
import copy
import csv
import hashlib
import io
import json
import queue
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import PIL
import torch
from PIL import Image, features as pillow_features
from pillow_heif import register_heif_opener
from torchvision import transforms

from evaluate_illumination_robustness import metrics_from_confusion
from fastvit_flower_specialized import FastViTFlowerSpecialized
from train_fastvit900_staged import load_backbone

register_heif_opener()

CLASS_NAMES = ["magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"]
COMMON_NAMES = {
    "magnolia_denudata": "玉兰",
    "jacaranda_mimosifolia": "蓝花楹",
    "wisteria_sinensis": "紫藤",
}
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_JSON_BYTES = 45 * 1024 * 1024
MAX_UPLOAD_PIXELS = 50_000_000


class ServiceBusyError(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_jpeg(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=95)
    return output.getvalue()


def decode_upload(payload: dict) -> tuple[Image.Image, str]:
    encoded = payload.get("image_base64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("缺少 image_base64")
    if encoded.startswith("data:"):
        if ";base64," not in encoded:
            raise ValueError("仅支持 base64 图片")
        encoded = encoded.split(";base64,", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图片 base64 无法解码") from exc
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("图片为空或超过30MB")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            source_format = probe.format
            if source_format not in {"JPEG", "PNG", "WEBP", "HEIF"}:
                raise ValueError("仅支持 JPEG、PNG、WebP、HEIC、HEIF")
            if probe.width * probe.height > MAX_UPLOAD_PIXELS:
                raise ValueError("图片像素超过5000万")
            probe.verify()
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB"), source_format
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法读取图片") from exc


class FPFNetService:
    def __init__(self, root: Path, device_name: str, batch_size: int, allow_nonarchive_runtime: bool = False):
        self.root = root.resolve()
        self.allow_nonarchive_runtime = allow_nonarchive_runtime
        self.archive_runtime_match = PIL.__version__ == "11.1.0" and pillow_features.version("jpg") == "9.0"
        if not self.archive_runtime_match:
            message = (
                "完整测试归档复核需要原Conda版 Pillow 11.1.0（JPEG 9.0），"
                "请使用 start_local_web.ps1 启动"
            )
            if not allow_nonarchive_runtime:
                raise RuntimeError(message)
            print("警告：当前图像解码环境不同，归档一致性以134张实际预测对比为准", flush=True)
        torch.set_num_threads(4)
        Image.MAX_IMAGE_PIXELS = 200_000_000
        self.device = torch.device(
            device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size
        self.inference_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.run_state = {"status": "idle", "done": 0, "total": 134, "archive_verified": False}
        self.base_images = None

        checkpoint = self.root / "models/ablation/pscf_fsag_seed11.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        backbone = load_backbone().eval()
        self.prefix = torch.nn.Sequential(backbone.stem, *list(backbone.stages[:3])).to(self.device).eval()
        tail = torch.nn.Sequential(backbone.stages[3], backbone.final_conv).eval()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["variant"] != "pscf_fsag" or saved["classes"] != CLASS_NAMES:
            raise ValueError("checkpoint 不是预期的 FPF-Net seed11")
        state = saved["state_dict"]
        head = {"weight": state["head.weight"], "bias": state["head.bias"]}
        self.model = FastViTFlowerSpecialized(tail, head, saved["variant"]).to(self.device).eval()
        self.model.load_state_dict(state, strict=True)
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = sha256(checkpoint)
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.geometry = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        ])
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)

        self.data_dir = self.root / "data/new_flowers_70_15_15"
        annotations = json.loads((self.data_dir / "annotations.json").read_text(encoding="utf-8"))
        self.validation_items = sorted(
            (item for item in annotations if item["split"] == "val"), key=lambda item: item["image_id"]
        )
        self.test_items = sorted(
            (item for item in annotations if item["split"] == "test"), key=lambda item: item["image_id"]
        )
        if len(self.validation_items) != 134:
            raise ValueError(f"固定验证集应为134张，实际为{len(self.validation_items)}")
        if len(self.test_items) != 134:
            raise ValueError(f"固定测试集应为134张，实际为{len(self.test_items)}")
        self.archived_predictions = {}
        with (self.root / "results/test_predictions_ablation.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            for row in csv.DictReader(handle):
                if row["variant"] == "pscf_fsag" and int(row["seed"]) == 11:
                    self.archived_predictions[row["image_id"]] = row["predicted_label"]
        expected_ids = {item["image_id"] for item in self.test_items}
        if len(self.archived_predictions) != 134 or set(self.archived_predictions) != expected_ids:
            raise ValueError("seed11 归档预测与134张测试图不一致")
        archived_metrics = json.loads(
            (self.root / "results/results_full_model_class_metrics.json").read_text(encoding="utf-8")
        )
        self.archived_test = next(
            item["test"] for item in archived_metrics["seed_runs"] if int(item["seed"]) == 11
        )
        self.predict_queue = queue.Queue(maxsize=8)
        self.predict_batch_max = 4
        self.batch_wait_seconds = 0.10
        threading.Thread(target=self._batch_worker, daemon=True).start()

    def is_busy(self) -> bool:
        return self.predict_queue.full()

    def health(self) -> dict:
        return {
            "ready": True,
            "model": "FastViT-T8 + PSCF + FSAG",
            "seed": 11,
            "checkpoint": self.checkpoint.name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "device": str(self.device),
            "device_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "pillow": PIL.__version__,
            "jpeg_decoder": pillow_features.version("jpg"),
            "archive_runtime_match": self.archive_runtime_match,
            "test_count": 134,
            "validation_count": 134,
            "validation_sample_enabled": True,
            "heic_heif_to_jpeg": True,
            "dynamic_batching": True,
            "predict_batch_max": self.predict_batch_max,
            "batch_wait_ms": round(self.batch_wait_seconds * 1000),
            "prediction_queue_size": self.predict_queue.qsize(),
            "prediction_queue_limit": self.predict_queue.maxsize,
            "busy": self.is_busy(),
            "scores_are_uncalibrated": True,
        }

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict(self, image: Image.Image) -> dict:
        total_start = time.perf_counter()
        preprocess_start = time.perf_counter()
        tensor = self.transform(image)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000
        job = {
            "tensor": tensor, "event": threading.Event(), "enqueued_at": time.perf_counter(),
            "result": None, "error": None,
        }
        try:
            self.predict_queue.put_nowait(job)
        except queue.Full as exc:
            raise ServiceBusyError("当前使用人数过多，请稍等") from exc
        job["event"].wait()
        if job["error"] is not None:
            raise job["error"]
        result = job["result"]
        result["timing_ms"]["preprocess"] = round(preprocess_ms, 2)
        result["timing_ms"]["total"] = round((time.perf_counter() - total_start) * 1000, 2)
        return result

    def _batch_worker(self) -> None:
        while True:
            jobs = [self.predict_queue.get()]
            deadline = time.monotonic() + self.batch_wait_seconds
            while len(jobs) < self.predict_batch_max:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    jobs.append(self.predict_queue.get(timeout=remaining))
                except queue.Empty:
                    break
            try:
                self._predict_batch(jobs)
            except Exception as exc:
                for job in jobs:
                    job["error"] = exc
            finally:
                for job in jobs:
                    job["event"].set()
                    self.predict_queue.task_done()

    def _predict_batch(self, jobs: list[dict]) -> None:
        batch_size = len(jobs)
        with self.inference_lock:
            queue_times = [(time.perf_counter() - job["enqueued_at"]) * 1000 for job in jobs]
            tensor = torch.stack([job["tensor"] for job in jobs]).to(self.device)
            self._sync()
            inference_start = time.perf_counter()
            with torch.no_grad():
                probabilities = self.model(self.prefix(tensor)).softmax(dim=-1).cpu()
            self._sync()
            inference_ms = (time.perf_counter() - inference_start) * 1000
        for job, values, queue_ms in zip(jobs, probabilities, queue_times):
            scores = [
                {"label": name, "common_name": COMMON_NAMES[name], "score": float(values[index])}
                for index, name in enumerate(CLASS_NAMES)
            ]
            scores.sort(key=lambda item: item["score"], reverse=True)
            job["result"] = {
                "prediction": scores[0]["label"],
                "common_name": scores[0]["common_name"],
                "scores": scores,
                "seed": 11,
                "device": str(self.device),
                "batch_size": batch_size,
                "scores_are_uncalibrated": True,
                "timing_ms": {
                    "preprocess": 0, "queue": round(queue_ms, 2),
                    "inference": round(inference_ms, 2), "total": 0,
                },
            }

    def random_validation_sample(self) -> dict:
        candidates = self.validation_items.copy()
        random.SystemRandom().shuffle(candidates)
        for item in candidates:
            raw = (self.data_dir / item["relative_path"]).read_bytes()
            with Image.open(io.BytesIO(raw)) as source:
                mime = Image.MIME[source.format]
                image = source.convert("RGB")
            result = self.predict(image)
            if result["prediction"] != item["label"]:
                continue
            result.update({
                "image_base64": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
                "image_id": item["image_id"],
                "true_label": item["label"],
                "true_common_name": COMMON_NAMES[item["label"]],
                "source": "validation",
                "correct": True,
            })
            return result
        raise RuntimeError("当前运行环境下没有预测正确的验证集图片")

    def start_test_run(self) -> bool:
        with self.state_lock:
            if self.run_state["status"] in {"waiting", "running"}:
                return False
            self.run_state = {"status": "waiting", "done": 0, "total": 134, "archive_verified": False}
        thread = threading.Thread(target=self._run_test_safely, daemon=True)
        thread.start()
        return True

    def get_run_state(self) -> dict:
        with self.state_lock:
            return copy.deepcopy(self.run_state)

    def _set_state(self, **values) -> None:
        with self.state_lock:
            self.run_state.update(values)

    def _run_test_safely(self) -> None:
        try:
            self._run_test()
        except Exception as exc:
            self._set_state(status="failed", error=str(exc), archive_verified=False)

    def _run_test(self) -> None:
        self._set_state(status="running")
        with self.inference_lock:
            if self.base_images is None:
                loaded = []
                for item in self.test_items:
                    with Image.open(self.data_dir / item["relative_path"]) as image:
                        loaded.append(self.geometry(image.convert("RGB")))
                self.base_images = torch.stack(loaded)
            probabilities = []
            with torch.no_grad():
                for start in range(0, len(self.test_items), self.batch_size):
                    raw = self.base_images[start:start + self.batch_size].to(self.device)
                    normalized = (raw - self.mean) / self.std
                    probabilities.append(self.model(self.prefix(normalized)).softmax(dim=-1).cpu())
                    self._set_state(done=min(start + self.batch_size, 134))
        scores = torch.cat(probabilities)
        predicted = scores.argmax(dim=-1).tolist()
        rows = []
        matrix = np.zeros((3, 3), dtype=np.int64)
        for index, item in enumerate(self.test_items):
            prediction = CLASS_NAMES[predicted[index]]
            truth = item["label"]
            matrix[CLASS_NAMES.index(truth), predicted[index]] += 1
            score_values = scores[index]
            rows.append({
                "index": index + 1,
                "image_id": item["image_id"],
                "true_label": truth,
                "true_common_name": COMMON_NAMES[truth],
                "predicted_label": prediction,
                "predicted_common_name": COMMON_NAMES[prediction],
                "correct": int(prediction == truth),
                "top1_softmax": float(score_values[predicted[index]]),
                "scores": {
                    name: float(score_values[class_index]) for class_index, name in enumerate(CLASS_NAMES)
                },
            })
        metrics = metrics_from_confusion(matrix)
        mismatches = [
            item["image_id"] for item, prediction_index in zip(self.test_items, predicted)
            if self.archived_predictions[item["image_id"]] != CLASS_NAMES[prediction_index]
        ]
        metric_match = all(
            abs(metrics[key] - self.archived_test[key]) < 1e-12
            for key in ("accuracy", "macro_recall", "macro_f1")
        )
        verified = not mismatches and metric_match and metrics["confusion_matrix"] == self.archived_test["confusion_matrix"]
        if not verified and not self.allow_nonarchive_runtime:
            raise RuntimeError(f"seed11 完整测试与原归档不一致：{mismatches[:5]}")
        self._set_state(
            status="completed", done=134, archive_verified=verified, archive_mismatches=mismatches,
            archive_runtime_match=self.archive_runtime_match, rows=rows, metrics=metrics,
            correct_count=metrics["correct_count"], error_count=134 - metrics["correct_count"],
            class_names=CLASS_NAMES, class_common_names=[COMMON_NAMES[name] for name in CLASS_NAMES],
            checkpoint_sha256=self.checkpoint_sha256, device=str(self.device),
        )

    def csv_bytes(self, errors_only: bool) -> bytes:
        state = self.get_run_state()
        if state["status"] != "completed" or not state.get("archive_verified"):
            raise RuntimeError("完整测试尚未通过归档核验")
        rows = [row for row in state["rows"] if not errors_only or not row["correct"]]
        output = io.StringIO()
        fields = ["index", "image_id", "true_label", "predicted_label", "correct", "top1_softmax",
                  *[f"score_{name}" for name in CLASS_NAMES]]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            safe_id = row["image_id"]
            if safe_id.startswith(("=", "+", "-", "@")):
                safe_id = "'" + safe_id
            writer.writerow({
                "index": row["index"], "image_id": safe_id,
                "true_label": row["true_label"], "predicted_label": row["predicted_label"],
                "correct": row["correct"], "top1_softmax": f"{row['top1_softmax']:.9f}",
                **{f"score_{name}": f"{row['scores'][name]:.9f}" for name in CLASS_NAMES},
            })
        return b"\xef\xbb\xbf" + output.getvalue().encode("utf-8")


class LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, service: FPFNetService, html_path: Path, allowed_hosts: set[str]):
        self.service = service
        self.html_path = html_path
        self.allowed_hosts = allowed_hosts
        super().__init__(address, handler)


class Handler(BaseHTTPRequestHandler):
    server: LocalHTTPServer

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def _local_request(self) -> bool:
        expected = self.server.allowed_hosts
        if self.headers.get("Host", "") not in expected:
            return False
        origin = self.headers.get("Origin")
        return not origin or urlparse(origin).netloc in expected

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200, filename: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict, status: int = 200):
        self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _read_json(self) -> dict:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ValueError("Content-Type 必须为 application/json")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_JSON_BYTES:
            raise ValueError("请求体为空或超过限制")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("JSON 必须为对象")
        return payload

    def do_GET(self):
        if not self._local_request():
            self._send_json({"error": "仅允许本机或指定服务地址访问"}, 403)
            return
        parsed = urlparse(self.path)
        if parsed.path == "/":
            data = self.server.html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                             "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/health":
            self._send_json(self.server.service.health())
        elif parsed.path == "/api/test-runs/current":
            self._send_json(self.server.service.get_run_state())
        elif parsed.path == "/api/test-runs/current/csv":
            errors_only = parse_qs(parsed.query).get("errors_only", ["0"])[0] == "1"
            try:
                data = self.server.service.csv_bytes(errors_only)
                filename = "fpfnet_seed11_errors.csv" if errors_only else "fpfnet_seed11_test134.csv"
                self._send_bytes(data, "text/csv; charset=utf-8", filename=filename)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, 409)
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if not self._local_request():
            self._send_json({"error": "仅允许本机或指定服务地址访问"}, 403)
            return
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/predict":
                image, source_format = decode_upload(self._read_json())
                if source_format == "HEIF":
                    with Image.open(io.BytesIO(encode_jpeg(image))) as converted:
                        image = converted.convert("RGB")
                self._send_json(self.server.service.predict(image))
            elif parsed.path == "/api/convert-to-jpeg":
                image, source_format = decode_upload(self._read_json())
                if source_format != "HEIF":
                    raise ValueError("仅 HEIC、HEIF 图片需要转换为 JPEG")
                self._send_bytes(encode_jpeg(image), "image/jpeg")
            elif parsed.path == "/api/validation-sample":
                self._send_json(self.server.service.random_validation_sample())
            elif parsed.path == "/api/test-runs":
                started = self.server.service.start_test_run()
                if not started:
                    self._send_json({"error": "完整测试正在运行"}, 409)
                else:
                    self._send_json({"status": "waiting", "done": 0, "total": 134}, 202)
            else:
                self._send_json({"error": "Not found"}, 404)
        except ServiceBusyError as exc:
            self._send_json({"error": str(exc), "busy": True}, 503)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def lan_ipv4() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 80))
        return probe.getsockname()[0]
    finally:
        probe.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lan", action="store_true", help="允许同一局域网内的设备通过本机 IPv4 地址访问")
    parser.add_argument("--public-url", help="独立服务器的公开入口，例如 https://flowers.example.com")
    parser.add_argument("--allow-nonarchive-runtime", action="store_true",
                        help="允许不同JPEG解码环境运行，归档一致性仍按实际预测对比")
    args = parser.parse_args()
    if args.lan and args.public_url:
        parser.error("--lan 与 --public-url 不能同时使用")
    if not 1 <= args.port <= 65535 or not 1 <= args.batch_size <= 64:
        raise ValueError("端口或 batch-size 不合法")
    service = FPFNetService(args.root, args.device, args.batch_size, args.allow_nonarchive_runtime)
    html_path = Path(__file__).with_name("local_web.html")
    allowed_hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    bind_host = "127.0.0.1"
    url = f"http://127.0.0.1:{args.port}"
    if args.lan:
        bind_host = "0.0.0.0"
        lan_ip = lan_ipv4()
        allowed_hosts.add(f"{lan_ip}:{args.port}")
        url = f"http://{lan_ip}:{args.port}"
    elif args.public_url:
        public = urlparse(args.public_url)
        if public.scheme not in {"http", "https"} or not public.netloc or public.path not in {"", "/"}:
            raise ValueError("public-url 仅支持 http(s)://主机名[:端口]，不能包含路径")
        bind_host = "0.0.0.0"
        allowed_hosts.add(public.netloc)
        url = f"{public.scheme}://{public.netloc}"
    server = LocalHTTPServer((bind_host, args.port), Handler, service, html_path, allowed_hosts)
    print(json.dumps(service.health(), ensure_ascii=False), flush=True)
    print(f"FPF-Net 本地网页：http://127.0.0.1:{args.port}", flush=True)
    if args.lan:
        print(f"FPF-Net 局域网网页：{url}", flush=True)
    elif args.public_url:
        print(f"FPF-Net 公网入口：{url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

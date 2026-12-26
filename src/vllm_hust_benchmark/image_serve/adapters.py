"""One image per request. Only validated RGB images count toward throughput."""

import base64
import hashlib
import io
import json

from PIL import Image


def payload(args, prompt):
    body = {"model": args.model, "prompt": prompt}
    if args.backend == "tasks":
        body.update(task="t2i", image_width=args.size, image_height=args.size)
    else:
        body.update(size=f"{args.size}x{args.size}", n=1)
    if body.keys() & args.extra_body.keys():
        raise ValueError("extra-body cannot override the request contract")
    return {**body, **args.extra_body}


def validate(body, args, path):
    result = json.loads(body)
    if not isinstance(result, dict):
        raise TypeError("expected an object")
    if args.backend == "tasks":
        if result["model"] != args.model or result["task"] != "t2i":
            raise ValueError("wrong task or model")
        item = result
    else:
        if not isinstance(result["data"], list):
            raise ValueError("expected an image list")
        (item,) = result["data"]
    raw = base64.b64decode(item["b64_json"], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG" or image.size != (args.size, args.size):
            raise ValueError("expected one PNG of requested size")
        rgb = image.convert("RGB")
        if all(lo == hi for lo, hi in rgb.getextrema()):
            raise ValueError("constant image")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    path.write_bytes(raw)
    return digest

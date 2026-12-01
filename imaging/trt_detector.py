"""
YOLO on the Jetson without model.predict(): TensorRT called directly, everything on the GPU.

For each batch of tiles:
  1. our CUDA kernel (gpu_preprocess.py) writes the tiles straight into TensorRT's input buffer
  2. TensorRT runs the network. Raw output: (n, 4 + n_classes, 8400) = for each tile, 8400
     candidate boxes, each with (centre x, centre y, width, height) and one score per class
  3. decode + NMS with torch/torchvision on the GPU; only the surviving boxes go to the CPU

This reproduces what Ultralytics' predict() does for a 640x640 tile - the same "best class"
rule, FP16 box maths, NMS and clipping - without its overhead: no input check that waits on
the GPU, no copy of the batch back to the CPU, no Results objects. check_gpu.py compares them.

Loads engines exported by Ultralytics (`yolo export ... format=engine`), which start with a
small JSON header holding the class names.
"""
import json

import cupy as cp
import numpy as np
import tensorrt as trt
import torch
from torchvision.ops import batched_nms

from gpu_preprocess import preprocess_tiles, upload

_TORCH_DTYPE = {np.dtype(np.float16): torch.float16, np.dtype(np.float32): torch.float32}
MAX_DET = 300      # Ultralytics' default cap on boxes per image (per tile here)


def read_engine_file(path):
    """Ultralytics' .engine file = [4-byte little-endian length][JSON metadata][TensorRT engine].
    Returns (metadata dict, engine bytes); metadata is {} for a plain TensorRT engine."""
    with open(path, "rb") as f:
        data = f.read()
    n = int.from_bytes(data[:4], "little")
    if 0 < n <= len(data) - 4:
        try:
            return json.loads(data[4:4 + n]), data[4 + n:]
        except ValueError:          # engine bytes aren't JSON: there was no header
            pass
    return {}, data


class TensorRTDetector:
    """Has .names like an Ultralytics model, so detection.py and annotate() work with either."""

    def __init__(self, engine_path, tile=640, max_batch=8):
        meta, blob = read_engine_file(engine_path)
        names = meta.get("names")
        if not names:
            raise ValueError(f"{engine_path} has no class names in its header - export it with Ultralytics")
        self.names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
        self.nc = len(self.names)
        self.tile = tile

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not load {engine_path}. It only runs on the TensorRT "
                               "version it was built with: re-export it (see README).")
        self.context = self.engine.create_execution_context()

        io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"expected a YOLO detect engine (1 input, 1 output), got {inputs} -> {outputs}")
        self.in_name, self.out_name = inputs[0], outputs[0]
        in_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.in_name)))
        out_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.out_name)))

        # Dynamic engine (exported with dynamic=True): any batch up to the profile's max.
        # Static engine: always runs its fixed batch; spare slots hold stale tiles whose output is ignored.
        shape = tuple(self.engine.get_tensor_shape(self.in_name))
        self.dynamic = -1 in shape
        if self.dynamic:
            max_shape = tuple(self.engine.get_tensor_profile_shape(self.in_name, 0)[2])
            if max_batch > max_shape[0]:
                raise ValueError(f"engine allows batches up to {max_shape[0]}, asked for {max_batch}")
            self.capacity = max_batch
        else:
            if shape[2:] != (tile, tile):
                raise ValueError(f"engine input is {shape}, expected tiles of {tile}x{tile}")
            self.capacity = shape[0]
        full = (self.capacity, 3, tile, tile)
        if self.dynamic:
            self.context.set_input_shape(self.in_name, full)
        self._n = self.capacity                    # batch size the context is currently set for

        out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        if len(out_shape) != 3 or out_shape[1] != 4 + self.nc:
            raise ValueError(f"engine output is {out_shape}; expected raw YOLO output "
                             f"(batch, {4 + self.nc}, candidates). Was it exported with nms=True?")

        # Buffers live for the whole run; TensorRT reads/writes them directly, no copies.
        self.stream = torch.cuda.Stream()
        self.input = torch.empty(full, dtype=_TORCH_DTYPE[in_dtype], device="cuda")
        self.output = torch.empty(out_shape, dtype=_TORCH_DTYPE[out_dtype], device="cuda")
        self.context.set_tensor_address(self.in_name, self.input.data_ptr())
        self.context.set_tensor_address(self.out_name, self.output.data_ptr())

        # The kernel writes FP16. With an FP16 engine input it writes straight into TensorRT's
        # buffer (cp.from_dlpack = the same GPU memory seen from CuPy); otherwise into a staging
        # buffer that's converted on copy.
        if self.input.dtype == torch.float16:
            self._staging = None
            self._kernel_out = cp.from_dlpack(self.input)
        else:
            self._staging = torch.empty(full, dtype=torch.float16, device="cuda")
            self._kernel_out = cp.from_dlpack(self._staging)
        self._class_tensors = {}

    # ---------- per photo ----------
    def detect_tiles(self, image, origins, class_ids=None, conf=0.25, iou=0.5, batch_size=8):
        """Same contract as detection.detect_tiles: per-tile boxes in full-photo pixels,
        before merging across seams. Returns (boxes (N, 4), scores (N,), classes (N,))."""
        if batch_size > self.capacity:
            raise ValueError(f"batch_size {batch_size} > engine batch {self.capacity}")
        parts = []
        # One stream for everything: the CuPy kernel, TensorRT and torch all queue work on it,
        # so each step starts only when the previous one has finished - with no CPU waiting.
        with torch.inference_mode(), torch.cuda.stream(self.stream), \
                cp.cuda.ExternalStream(self.stream.cuda_stream):
            image_gpu = upload(image)                 # whole photo to the GPU once
            for start in range(0, len(origins), batch_size):
                out = self._infer(image_gpu, origins[start:start + batch_size])
                boxes, scores, classes, tiles = self._decode(out, class_ids, conf, iou)
                parts.append((boxes, scores, classes, tiles + start))
            boxes, scores, classes, tiles = (torch.cat(p).cpu().numpy() for p in zip(*parts))

        # Same order as the Ultralytics path (tile by tile, best score first), then tile -> photo
        # coords. Done in float64 on the CPU, like the Ultralytics path, so the sums round the same.
        order = np.lexsort((-scores, tiles))
        boxes, scores, classes, tiles = boxes[order], scores[order], classes[order], tiles[order]
        offsets = np.asarray(origins, dtype=np.float64).reshape(-1, 2)[tiles]
        return boxes + np.tile(offsets, 2), scores, classes.astype(int)

    def warmup(self):
        """First runs are slow (kernel compile, TensorRT setup): do one before timing anything."""
        self.detect_tiles(np.zeros((self.tile, self.tile, 3), np.uint8), [(0, 0)])

    # ---------- per batch ----------
    def _infer(self, image_gpu, chunk):
        n = len(chunk)
        preprocess_tiles(image_gpu, chunk, self.tile, out=self._kernel_out[:n])
        if self._staging is not None:
            self.input[:n].copy_(self._staging[:n])
        if self.dynamic and n != self._n:                 # only when the batch size changes
            if not self.context.set_input_shape(self.in_name, (n, 3, self.tile, self.tile)):
                raise ValueError(f"batch of {n} is outside the engine's optimisation profile")
            self._n = n
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        return self.output[:n]

    def _decode(self, out, class_ids, conf, iou):
        """Raw output (n, 4 + nc, 8400) -> surviving boxes, all still on the GPU.
        Mirrors ultralytics.utils.nms.non_max_suppression (best-class mode)."""
        score, cls = out[:, 4:].max(1)                   # (n, 8400): each candidate's best class
        keep = score > conf
        if class_ids is not None:
            # Like Ultralytics, filter AFTER picking the best class: a candidate that is 0.4 bear
            # but 0.5 dog is a dog, and is dropped.
            keep &= torch.isin(cls, self._classes(class_ids))
        tile, cand = keep.nonzero(as_tuple=True)          # the CPU waits here: it needs the count

        xywh = out[tile, :4, cand]                        # (k, 4), still in the network's dtype
        xy, half_wh = xywh[:, :2], xywh[:, 2:] / 2
        boxes = torch.cat((xy - half_wh, xy + half_wh), 1).float()   # FP16 maths, like Ultralytics
        scores = score[tile, cand].float()
        classes = cls[tile, cand]

        # One NMS call for the whole batch: the group id keeps tiles (and classes) apart, so a
        # box can only suppress boxes of the same class in the same tile.
        kept = batched_nms(boxes, scores, tile * self.nc + classes, iou)   # best score first
        kept = self._max_per_tile(kept, tile, len(out))
        boxes = boxes[kept].clamp_(0, self.tile)          # clipped to the tile after NMS, like Ultralytics
        return boxes, scores[kept], classes[kept], tile[kept]

    @staticmethod
    def _max_per_tile(kept, tile, n_tiles, max_det=MAX_DET):
        """Ultralytics keeps only the max_det best boxes per image (= per tile here).
        `kept` is sorted best score first; keep each tile's first max_det entries."""
        t = tile[kept]
        order = torch.argsort(t, stable=True)            # group by tile, score order kept inside
        kept, t = kept[order], t[order]
        counts = torch.bincount(t, minlength=n_tiles)
        first = torch.cumsum(counts, 0) - counts          # where each tile's group starts
        rank = torch.arange(len(t), device=t.device) - first[t]
        return kept[rank < max_det]

    def _classes(self, class_ids):
        key = tuple(class_ids)
        if key not in self._class_tensors:
            self._class_tensors[key] = torch.tensor(key, device="cuda")
        return self._class_tensors[key]

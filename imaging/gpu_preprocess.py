"""
Tile preprocessing on the GPU with a hand-written CUDA kernel (run through CuPy).

Does in one pass what Ultralytics otherwise does on the CPU for every tile:
crop a TILE x TILE window out of the full photo, BGR -> RGB, interleaved (HWC)
-> planar (CHW), scale 0..255 -> 0..1, and store as FP16. The result is an
(n_tiles, 3, TILE, TILE) float16 array that is already on the GPU, ready for the model.

    image_gpu = upload(image)                      # once per photo
    batch = preprocess_tiles(image_gpu, origins)   # once per batch of tiles

The CUDA C source below is compiled the first time it's used (by NVRTC, through
CuPy) and cached on disk after that (CUPY_CACHE_DIR, set in run.sh).

reference_tiles() does exactly the same in numpy; check_gpu.py compares the two.
"""
import cupy as cp
import numpy as np

PAD_VALUE = 114        # grey for pixels outside the photo: what Ultralytics pads with in training
BLOCK = (32, 8, 1)     # threads per block: 32 columns (one warp) x 8 rows

_SOURCE = r"""
#include <cuda_fp16.h>

// One thread per output pixel (b, ty, tx):
//   blockIdx.x/threadIdx.x -> column tx inside the tile. Neighbouring threads in a warp
//                             get neighbouring columns, so their reads and writes are
//                             close together in memory and combine into few transactions.
//   blockIdx.y/threadIdx.y -> row ty inside the tile
//   blockIdx.z             -> which tile b of the batch
extern "C" __global__
void tiles_to_chw_fp16(const unsigned char* __restrict__ src,  // photo: H x W x 3, BGR, row by row
                       int width, int height,
                       const int* __restrict__ origins,         // n_tiles x 2: (x0, y0) of each tile
                       int tile,
                       int pad_value,                           // 0..255, used outside the photo
                       __half* __restrict__ out)                // n_tiles x 3 x tile x tile, RGB
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (tx >= tile || ty >= tile) return;   // the grid is rounded up, so some threads are spare

    int x = origins[2 * b]     + tx;        // this pixel's position in the full photo
    int y = origins[2 * b + 1] + ty;

    float r, g, bl;
    if (x < width && y < height) {
        size_t i = ((size_t)y * width + x) * 3;   // src[(y*W + x)*3 + c], c: 0=B 1=G 2=R
        bl = src[i]     / 255.0f;
        g  = src[i + 1] / 255.0f;
        r  = src[i + 2] / 255.0f;
    } else {
        // Tile hangs off the photo (only when the photo is <= tile px on a side):
        // CUDA doesn't bounds-check, so reading src here would be garbage or a crash.
        r = g = bl = pad_value / 255.0f;
    }

    size_t plane = (size_t)tile * tile;                          // one channel of one tile
    size_t o = (size_t)b * 3 * plane + (size_t)ty * tile + tx;   // out[b][0][ty][tx]
    out[o]             = __float2half_rn(r);                     // R plane
    out[o + plane]     = __float2half_rn(g);                     // G plane
    out[o + 2 * plane] = __float2half_rn(bl);                    // B plane
}
"""

_kernel = cp.RawKernel(_SOURCE, "tiles_to_chw_fp16")


def upload(image: np.ndarray) -> cp.ndarray:
    """Copy a full H x W x 3 uint8 BGR photo to the GPU (do this once per photo)."""
    return cp.asarray(np.ascontiguousarray(image, dtype=np.uint8))


def preprocess_tiles(image_gpu: cp.ndarray, origins, tile: int = 640,
                     out: cp.ndarray | None = None) -> cp.ndarray:
    """Cut tiles at `origins` [(x0, y0), ...] out of `image_gpu` and return them as an
    (n, 3, tile, tile) float16 RGB array in 0..1, on the GPU.

    origins can be a list or an (n, 2) int32 cupy array. Pass `out` to reuse a buffer.
    """
    if image_gpu.ndim != 3 or image_gpu.shape[2] != 3 or image_gpu.dtype != cp.uint8 \
            or not image_gpu.flags.c_contiguous:
        raise ValueError("image_gpu must be a contiguous H x W x 3 uint8 array (use upload())")
    h, w = image_gpu.shape[:2]
    if not isinstance(origins, cp.ndarray):
        origins = cp.asarray(np.asarray(origins, dtype=np.int32).reshape(-1, 2))
    n = origins.shape[0]
    if out is None:
        out = cp.empty((n, 3, tile, tile), dtype=cp.float16)
    elif out.shape != (n, 3, tile, tile) or out.dtype != cp.float16 or not out.flags.c_contiguous:
        raise ValueError(f"out must be a contiguous ({n}, 3, {tile}, {tile}) float16 array")

    grid = (-(-tile // BLOCK[0]), -(-tile // BLOCK[1]), n)    # ceil division
    _kernel(grid, BLOCK, (image_gpu, np.int32(w), np.int32(h), origins,
                          np.int32(tile), np.int32(PAD_VALUE), out))
    return out


def reference_tiles(image: np.ndarray, origins, tile: int = 640) -> np.ndarray:
    """The same as preprocess_tiles, in numpy on the CPU. Used to check the kernel."""
    tiles = np.full((len(origins), tile, tile, 3), PAD_VALUE, dtype=np.uint8)
    for k, (x, y) in enumerate(origins):
        crop = image[y:y + tile, x:x + tile]          # smaller than tile at the photo's edge
        tiles[k, :crop.shape[0], :crop.shape[1]] = crop
    chw = tiles[..., ::-1].transpose(0, 3, 1, 2)      # BGR -> RGB, HWC -> CHW
    return (chw.astype(np.float32) / np.float32(255)).astype(np.float16)

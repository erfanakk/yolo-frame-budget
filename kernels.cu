// Letterbox + colour conversion + BGR->RGB + /255 + HWC->CHW in one pass over the output pixels.
// Sampling matches cv2.INTER_LINEAR: half-pixel centres, 2x2 neighbours, no antialiasing.
typedef unsigned char u8;

// Float in [0,1] to IEEE half, round-to-nearest. Avoids needing cuda_fp16.h, so no CUDA toolkit is required.
__device__ inline unsigned short to_half(float f) {
    if (f < 6.103515625e-5f) return (unsigned short)(f * 16777216.0f + 0.5f);
    unsigned int b = __float_as_uint(f);
    return (unsigned short)(((b - (112u << 23)) + 0x1000u) >> 13);
}

__device__ inline void put(void* dst, int fp16, int i, float v) {
    v = fminf(fmaxf(v, 0.0f), 255.0f) / 255.0f;
    if (fp16) ((unsigned short*)dst)[i] = to_half(v);
    else ((float*)dst)[i] = v;
}

// Bilinear sample of channel c from an interleaved plane with ch channels.
__device__ inline float bilinear(const u8* p, int pitch, int w, int h, int ch, int c, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), w - 1.0f);
    y = fminf(fmaxf(y, 0.0f), h - 1.0f);
    int x0 = (int)x, y0 = (int)y;
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = p[y0 * pitch + x0 * ch + c], b = p[y0 * pitch + x1 * ch + c];
    float d = p[y1 * pitch + x0 * ch + c], e = p[y1 * pitch + x1 * ch + c];
    return (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
}

// is_nv12 = 0: src is packed BGR.  is_nv12 = 1: src is Y plane followed by interleaved UV (BT.709, limited range).
extern "C" __global__ void letterbox(const u8* src, void* dst, int sw, int sh, int pitch, int is_nv12,
                                     int nw, int nh, int left, int top, int dw, int dh, int fp16) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float r = 114.0f, g = 114.0f, b = 114.0f;
    int ix = x - left, iy = y - top;
    if (ix >= 0 && iy >= 0 && ix < nw && iy < nh) {
        float sx = (ix + 0.5f) * sw / nw - 0.5f, sy = (iy + 0.5f) * sh / nh - 0.5f;
        if (is_nv12) {
            const u8* uv = src + (size_t)pitch * sh;
            float cx = (sx + 0.5f) * 0.5f - 0.5f, cy = (sy + 0.5f) * 0.5f - 0.5f;
            float Y = 1.164383f * (bilinear(src, pitch, sw, sh, 1, 0, sx, sy) - 16.0f);
            float U = bilinear(uv, pitch, sw / 2, sh / 2, 2, 0, cx, cy) - 128.0f;
            float V = bilinear(uv, pitch, sw / 2, sh / 2, 2, 1, cx, cy) - 128.0f;
            r = Y + 1.792741f * V;
            g = Y - 0.213249f * U - 0.532909f * V;
            b = Y + 2.112402f * U;
        } else {
            b = bilinear(src, pitch, sw, sh, 3, 0, sx, sy);
            g = bilinear(src, pitch, sw, sh, 3, 1, sx, sy);
            r = bilinear(src, pitch, sw, sh, 3, 2, sx, sy);
        }
    }
    int n = dw * dh, i = y * dw + x;
    put(dst, fp16, i, r);
    put(dst, fp16, i + n, g);
    put(dst, fp16, i + 2 * n, b);
}

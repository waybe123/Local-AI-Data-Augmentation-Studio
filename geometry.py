from data import *
from PIL import ImageFilter, ImageOps, ImageDraw, ImageEnhance
import math, io


def area(v):
    return (
        abs(np.dot(v[:, 0], np.roll(v[:, 1], 1)) - np.dot(v[:, 1], np.roll(v[:, 0], 1)))
        / 2
    )


def clip(v):
    for axis in (0, 1):
        for b in (0, 1):
            out = []
            for x, y in zip(v, np.roll(v, -1, axis=0)):
                inside = lambda z: z[axis] >= 0 if b == 0 else z[axis] <= 1
                if inside(x):
                    out.append(x)
                if inside(x) != inside(y):
                    out.append(x + (y - x) * (b - x[axis]) / (y[axis] - x[axis]))
            if len(out) < 3:
                return np.empty((0, 2))
            v = np.array(out)
    return v


def rect(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def parse(line):
    a = line.split()
    k = int(a[0])
    v = np.array(a[1:], float)
    if k < 0 or not np.isfinite(v).all():
        raise ValueError("Invalid category or coordinate")
    box = len(v) == 4
    if box:
        x, y, w, h = v
        if min(w, h) <= 0:
            raise ValueError("Invalid box")
        v = rect(x - w / 2, y - h / 2, w, h)
    else:
        v = v.reshape(-1, 2)
    if len(v) < 3 or not area(v) or v.min() < -1e-6 or v.max() > 1.000001:
        raise ValueError("Invalid annotation")
    return k, v, box


def serialize(obj):
    k, v, box = obj
    a = np.r_[(v.min(0) + v.max(0)) / 2, np.ptp(v, axis=0)] if box else v.flatten()
    return str(k) + " " + " ".join(map(str, a.tolist()))


def overlay(im, objs, mask):
    im = im.convert("RGB")
    if mask is not None:
        tint = Image.new("RGB", im.size, "orange")
        im = Image.composite(
            Image.blend(im, tint, 0.4),
            im,
            Image.fromarray((np.array(mask) > 0).astype("uint8") * 255),
        )
    d = ImageDraw.Draw(im)
    for k, v, b in objs:
        if b:
            v = rect(*v.min(0), *np.ptp(v, axis=0))
        d.polygon(
            [tuple(pt) for pt in v * im.size],
            outline="#fb923c",
            width=max(1, im.width // 180),
        )
    return im


def warp(im, objs, mask, M, vis, minimum):
    w, h = im.size
    S = np.diag([w, h, 1])
    inv = np.linalg.inv(S @ M @ np.linalg.inv(S))
    inv /= inv[2, 2]

    def change(img, method):
        return img.transform(
            img.size, Image.Transform.PERSPECTIVE, inv.ravel()[:8], resample=method
        )

    out = []
    for k, v, b in objs:
        q = np.c_[v, np.ones(len(v))] @ M.T
        v = q[:, :2] / q[:, 2:]
        c = clip(v)
        if (
            len(c)
            and area(c) > 0
            and area(c) >= area(v) * vis
            and area(c) * w * h >= minimum
        ):
            out.append((k, c, b))
    return (
        change(im, Image.Resampling.BILINEAR),
        out,
        change(mask, Image.Resampling.NEAREST) if mask is not None else None,
    )


ops = "Mirror Flip Rotate Crop CenterCrop Scale Shift Shear Perspective Pad Brightness Contrast Saturation Hue Gamma Warmth Gray Noise Salt Blur Motion JPEG Pixelate Shadow Fog Cutout".split()


def apply(im, objs, mask, policy, rng, vis=0.2, minimum=1):
    history = []
    for op, prob, lo, hi in policy:
        if op not in ops or not 0 <= prob <= 1 or not 0 <= lo <= hi <= 1:
            raise ValueError("Invalid operation or range")
        if rng.random() >= prob:
            continue
        s = rng.uniform(lo, hi)
        q = s * rng.choice([-1, 1])
        history.append((op, s, float(q)))
        if op in ops[:10]:
            w, h = im.size
            r = q * math.pi / 2
            c = math.cos(r)
            a = math.sin(r)
            M = np.eye(3)
            if op == "Mirror":
                M[0, 0] = -1
            if op == "Flip":
                M[1, 1] = -1
            if op == "Rotate":
                M[:2, :2] = [[c, -a * h / w], [a * w / h, c]]
            if op in ("Crop", "CenterCrop", "Scale", "Pad"):
                z = {"Scale": 1 + 0.7 * q, "Pad": 1 - 0.7 * s}.get(
                    op, 1 / (1 - 0.7 * s)
                )
                M[0, 0] = M[1, 1] = z
                if op == "Crop":
                    M[:2, 2] = rng.uniform(-0.5, 0.5, 2) * (z - 1)
            if op == "Shift":
                M[:2, 2] = [q * 0.4, s * rng.uniform(-0.4, 0.4)]
            if op == "Shear":
                M[0, 1] = q * 0.6
            if op == "Perspective":
                M[2, 0] = q * 0.65
            T = np.eye(3)
            T[:2, 2] = 0.5
            im, objs, mask = warp(
                im, objs, mask, T @ M @ np.linalg.inv(T), vis, minimum
            )
        elif op in ("Brightness", "Contrast", "Saturation"):
            im = {
                "Brightness": ImageEnhance.Brightness,
                "Contrast": ImageEnhance.Contrast,
                "Saturation": ImageEnhance.Color,
            }[op](im).enhance(1 + q)
        elif op == "Gray":
            im = im.convert("L").convert("RGB")
        elif op == "Blur":
            im = im.filter(ImageFilter.GaussianBlur(s * 4))
        elif op == "Motion":
            im = im.filter(
                ImageFilter.Kernel((5, 5), [0] * 10 + [s, s, 1, s, s] + [0] * 10)
            )
        elif op == "Fog":
            im = Image.blend(im, Image.new("RGB", im.size, "white"), s * 0.75)
        elif op == "JPEG":
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=max(1, int(98 - 96 * s)))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        elif op == "Pixelate":
            im = im.resize(
                tuple(max(1, int(i / (1 + 10 * s))) for i in im.size)
            ).resize(im.size, Image.Resampling.NEAREST)
        elif op == "Hue":
            v = np.array(im.convert("HSV"))
            v[:, :, 0] = (v[:, :, 0].astype(int) + int(q * 127)) % 256
            im = Image.frombytes("HSV", im.size, v.tobytes()).convert("RGB")
        else:
            v = np.asarray(im).astype(float)
            if op == "Noise":
                v += rng.normal(0, s * 75, v.shape)
            if op == "Salt":
                u = rng.random(v.shape[:2])
                v[u < s * 0.15] = 255
                v[u > 1 - s * 0.15] = 0
            if op == "Warmth":
                v += [q * 70, 0, -q * 70]
            if op == "Gamma":
                v = 255 * (v / 255) ** (2**q)
            if op == "Shadow":
                v[:, : im.width // 2] *= 1 - s
            if op == "Cutout":
                x, y = (rng.random(2) * im.size * 0.6).astype(int)
                v[y : y + int(im.height * s * 0.4), x : x + int(im.width * s * 0.4)] = 0
            im = Image.fromarray(v.clip(0, 255).astype("uint8"))
    return im, objs, mask, history

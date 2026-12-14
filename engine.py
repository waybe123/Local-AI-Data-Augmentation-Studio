from geometry import *
from collections import Counter, defaultdict
import csv, json

basic = [["Rotate", 0.6, 0.02, 0.1], ["Brightness", 0.6, 0.1, 0.25]]


def mix(x, y, kind, rng):
    j = rng.permutation(len(x))
    a = rng.uniform(0.2, 0.8)
    if kind == "MixUp":
        return a * x + (1 - a) * x[j], a * y + (1 - a) * y[j]
    z = x.copy().reshape(-1, 28, 28)
    s = int(28 * a)
    u, v = rng.integers(0, 29 - s, 2)
    z[:, u : u + s, v : v + s] = z[j, u : u + s, v : v + s]
    b = s * s / 784
    return z.reshape(x.shape), (1 - b) * y + b * y[j]


def evaluate(policy, seed, stop, kind):
    x, y, xt, yt = digits()
    X = x[:1600]
    Y = np.eye(10)[y[:1600]]

    def flat(a):
        return a.reshape(len(a), -1) / 255.0

    valid = flat(x[5000:5500])
    test = flat(xt[:1000])
    corrupt = np.clip(
        test + np.random.default_rng(seed).normal(0, 0.26, test.shape), 0, 1
    )
    out = {}
    for name, pol in [("Original", []), ("Basic", basic), ("Selected", policy)]:
        t = clock()
        rng = np.random.default_rng(seed)
        aug = np.random.default_rng(seed)

        def transform(v):
            return np.array(
                apply(Image.fromarray(v).convert("RGB"), [], None, pol, aug)[0].convert(
                    "L"
                )
            )

        train = flat(X)
        alt = flat(np.stack([transform(i) for i in X])) if pol else train
        W = np.zeros((784, 10))

        def predict(a):
            logits = a @ W
            z = np.exp(logits - logits.max(1, keepdims=True))
            return z / z.sum(1, keepdims=True)

        for epoch in range(8):
            if stop():
                raise InterruptedError()
            for j in rng.permutation(len(X)).reshape(-1, 64):
                a = (alt if epoch % 2 else train)[j]
                b = Y[j]
                if kind != "None" and name == "Selected":
                    a, b = mix(a, b, kind, aug)
                W -= 0.25 * a.T @ (predict(a) - b) / len(j)

        def metrics(a, b):
            prob = predict(a)
            pred = prob.argmax(1)
            cm = np.bincount(10 * b.astype(int) + pred, minlength=100).reshape(10, 10)
            return dict(
                accuracy=float((pred == b).mean()),
                f1=float(
                    (2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()
                ),
                loss=float(-np.log(prob[np.arange(len(b)), b] + 1e-12).mean()),
            )

        sec = clock() - t
        clean = metrics(test, yt[:1000])
        out[name] = dict(
            seconds=sec,
            validation=metrics(valid, y[5000:5500]),
            test=clean,
            noisy=metrics(corrupt, yt[:1000]),
            gap=metrics(train, y[:1600])["accuracy"] - clean["accuracy"],
        )
    return out


def sources(cfg):
    if not cfg.get("folder"):
        x, y, *_ = digits()
        for i, a in enumerate(x[: int(cfg.get("limit", 120))]):
            yield str(i), str(y[i]), Image.fromarray(a).convert("RGB"), [], None
        return
    root = Path(cfg["folder"]).resolve(strict=True)
    data = root / "images" if (root / "images").is_dir() else root
    classes = {}
    mapping = {}
    anns = defaultdict(list)
    if (root / "labels.csv").exists():
        with open(root / "labels.csv", encoding="utf-8-sig") as f:
            classes = {r["file"]: r["label"] for r in csv.DictReader(f)}
    if (root / "annotations.json").exists():
        co = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
        mapping = {r["file_name"]: r["id"] for r in co["images"]}
        for a in co["annotations"]:
            anns[a["image_id"]].append(a)
    for f in sorted(data.rglob("*")):
        if (
            f.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]
            or "masks" in f.relative_to(data).parts
        ):
            continue
        rel = f.relative_to(data)
        key = rel.as_posix()
        try:
            with Image.open(f) as image:
                if image.width * image.height > 8000000:
                    raise ValueError("Oversized")
                im = image.convert("RGB")
        except Exception:
            yield key, "corrupt", None, [], None
            continue
        label = (root / "labels" / rel).with_suffix(".txt")
        if not label.exists():
            label = f.with_suffix(".txt")
        mask = (root / "masks" / rel).with_suffix(".png")
        m = Image.open(mask).copy() if mask.exists() else None
        if m is not None and (m.size != im.size or m.mode not in ["P", "L", "1"]):
            raise ValueError("Expected aligned indexed masks")
        objs = []
        if mapping:
            if key not in mapping:
                raise ValueError("Missing COCO image")
            for a in anns[mapping[key]]:
                seg = a.get("segmentation", [])
                if seg and (not isinstance(seg, list) or len(seg) > 1):
                    raise ValueError("RLE and multipart instances unsupported")
                v = np.array(seg[0]).reshape(-1, 2) if seg else rect(*a["bbox"])
                objs.append(
                    parse(
                        serialize((int(a["category_id"]), v / im.size, not bool(seg)))
                    )
                )
        elif label.exists():
            objs = [
                parse(line) for line in label.read_text().splitlines() if line.strip()
            ]
        elif cfg.get("require") == "Yes" and m is None:
            raise ValueError("Missing annotations for " + key)
        yield key, classes.get(key, f.parent.name), im, objs, m


def run(cfg, p, emit=print, stop=lambda: False):
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    policy = json.loads(cfg.get("policy", json.dumps(basic)))
    n = int(cfg.get("copies", 1))
    size = int(cfg.get("size", 128))
    limit = int(cfg.get("limit", 120))
    target = int(cfg.get("target", 0))
    vis = float(cfg.get("visibility", 0.2))
    minimum = float(cfg.get("area", 1))
    if (
        not 1 <= n <= 12
        or not 24 <= size <= 512
        or not 1 <= limit <= 5000
        or not 0 <= target <= 5000
        or not 0 <= vis <= 1
        or minimum < 0
        or len(policy) > 24
    ):
        raise ValueError("Check resource limits")
    if limit * n * size**2 * 5 > min(1e9, shutil.disk_usage(p).free * 0.5):
        raise ValueError("Reduce export size")
    (p / "config.json").write_text(json.dumps(cfg))
    (p / "pipeline.json").write_text(json.dumps(policy))
    for key in ["images", "labels", "masks"]:
        (p / key).mkdir()
    co = dict(images=[], annotations=[], categories=[])
    cats = set()
    seen = set()
    outseen = set()
    before = Counter()
    after = Counter()
    issues = Counter()
    start = clock()
    idx = 0
    digest = hashlib.sha256()
    with (p / "manifest.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "source_id source split class output transforms width height brightness contrast edge_std objects".split()
        )
        for i, (key, cls, im, objs, m) in enumerate(sources(cfg)):
            if i >= limit:
                break
            if stop():
                raise InterruptedError()
            if im is None:
                issues["corrupt"] += 1
                continue
            source = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            digest.update(source.encode())
            digest.update(str((key, cls, [serialize(o) for o in objs])).encode())
            if m is not None:
                digest.update(m.tobytes())
            if source in seen:
                issues["duplicates"] += 1
                continue
            seen.add(source)
            split = ["validation", "test"] + ["train"] * 8
            split = split[int(source[:8], 16) % 10]
            if split == "train":
                before[cls] += 1
            w, h = im.size
            im = im.resize((size, size))
            if m is not None:
                m = m.resize(im.size, Image.Resampling.NEAREST)
            for j in range(n if split == "train" else 1):
                if stop():
                    raise InterruptedError()
                if split == "train" and target and after[cls] >= target:
                    break
                a, b, c, history = apply(
                    im, objs, m, policy if split == "train" else [], rng, vis, minimum
                )
                if not idx or (not (p / "preview").exists() and split == "train"):
                    overlay(im, objs, m).save(p / "original.png")
                    overlay(a, b, c).save(p / "after.png")
                    if split == "train":
                        (p / "preview").touch()
                name = f"{split}_{i}_{j}"
                idx += 1
                if split == "train":
                    after[cls] += 1
                f = p / "images" / (name + ".png")
                a.save(f)
                with Image.open(f) as check:
                    check.verify()
                if c is not None:
                    path = p / "masks" / (name + ".png")
                    c.save(path)
                    if not np.array_equal(np.asarray(c), np.asarray(Image.open(path))):
                        raise ValueError("Mask round trip")
                    if not np.asarray(c).any():
                        issues["empty_masks"] += 1
                label = p / "labels" / (name + ".txt")
                label.write_text("\n".join(serialize(o) for o in b))
                loaded = [parse(line) for line in label.read_text().splitlines()]
                if len(loaded) != len(b):
                    raise ValueError("Label round trip")
                issues["removed_objects"] += len(objs) - len(b)
                co["images"].append(
                    dict(id=idx, file_name=f.name, width=size, height=size)
                )
                for k, v, box in loaded:
                    cats.add(k)
                    v = v * size
                    co["annotations"].append(
                        dict(
                            id=len(co["annotations"]) + 1,
                            image_id=idx,
                            category_id=k,
                            area=float(area(v)),
                            iscrowd=0,
                            bbox=np.r_[v.min(0), np.ptp(v, axis=0)].tolist(),
                            segmentation=[] if box else [v.ravel().tolist()],
                        )
                    )
                g = np.asarray(a.convert("L"), float)
                outseen.add(hashlib.sha256(a.tobytes()).digest())
                safe = lambda s: (
                    "'" + s if s.startswith(("=", "+", "-", "@", "\t", "\r")) else s
                )
                writer.writerow(
                    [
                        source,
                        safe(key),
                        split,
                        safe(cls),
                        f.name,
                        json.dumps(history),
                        w,
                        h,
                        g.mean(),
                        g.std(),
                        np.diff(g).std(),
                        len(b),
                    ]
                )
                if idx == 1 or idx % 20 == 0:
                    emit(dict(processed=idx))
    if not idx:
        raise ValueError("No valid images")
    co["categories"] = [dict(id=k, name=str(k)) for k in sorted(cats)]
    (p / "annotations.json").write_text(json.dumps(co))
    if json.loads((p / "annotations.json").read_text()) != co:
        raise ValueError("COCO round trip")
    sec = clock() - start
    result = dict(
        images=idx,
        seconds=sec,
        rate=idx / sec,
        before=before,
        after=after,
        issues=issues,
        duplicate_rate=1 - len(outseen) / idx,
        hash=digest.hexdigest(),
        hardware=hardware(),
    )
    if cfg.get("compare") == "Yes":
        result["models"] = evaluate(policy, seed, stop, cfg.get("mix", "None"))
    (p / "report.json").write_text(json.dumps(result, indent=2))
    emit(result)

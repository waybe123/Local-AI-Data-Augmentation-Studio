from engine import *
import tempfile


def test():
    rng = np.random.default_rng(1)
    im = Image.new("L", (100, 100))
    ImageDraw.Draw(im).rectangle((10, 20, 29, 49), fill=7)
    objs = [parse("1 .2 .35 .2 .3"), parse("2 .1 .2 .3 .2 .3 .5 .1 .5")]
    a, b, m, h = apply(im.convert("RGB"), objs, im, [["Mirror", 1, 1, 1]], rng)
    assert np.array_equal(np.asarray(m), np.asarray(im)[:, ::-1])
    assert np.allclose(b[0][1].min(0), [0.7, 0.2]) and np.allclose(
        b[1][1].max(0), [0.9, 0.5]
    )
    assert np.isclose(area(clip(rect(-0.1, 0.2, 0.2, 0.3))), 0.03)
    for op in ops:
        apply(im.convert("RGB"), objs, im, [[op, 1, 0.3, 0.3]], rng)
    for method in ["MixUp", "CutMix"]:
        x, y = mix(
            np.stack([np.full(784, i) for i in range(5)]).astype(float),
            np.eye(5),
            method,
            rng,
        )
        assert np.allclose(y.sum(1), 1) and np.allclose(y @ np.arange(5), x.mean(1))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "images"
        data.mkdir()
        im.save(data / "x.png")
        im.save(data / "dup.png")
        (data / "x.txt").write_text("\n".join(map(serialize, objs)))
        (data / "dup.txt").write_text((data / "x.txt").read_text())
        p = root / "output"
        p.mkdir()
        run(dict(folder=str(root), copies=3), p)
        rows = list(sources(dict(folder=str(p))))
        assert rows and all(len(r[3]) == 2 for r in rows)
        assert json.loads((p / "report.json").read_text())["issues"]["duplicates"] == 1
        p = root / "batch"
        p.mkdir()
        run(dict(limit=150, copies=2, target=20), p)
        with open(p / "manifest.csv") as f:
            seen = {}
            for row in csv.DictReader(f):
                assert seen.setdefault(row["source_id"], row["split"]) == row["split"]
                if row["split"] != "train":
                    assert row["transforms"] == "[]"
        assert len(seen) >= 100
        try:
            p = root / "cancel"
            p.mkdir()
            run({}, p, stop=lambda: True)
        except InterruptedError:
            pass
        else:
            raise AssertionError()
    print("PASS")


if __name__ == "__main__":
    test()

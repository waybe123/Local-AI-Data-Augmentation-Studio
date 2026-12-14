from engine import *
import time

if __name__ == "__main__":
    p = cache / str(int(time.time() * 1000))
    p.mkdir()
    events = []
    run(
        dict(
            limit=200,
            seed=42,
            compare="Yes",
            policy=json.dumps([["Rotate", 1, 0.08, 0.16], ["Noise", 1, 0.15, 0.35]]),
        ),
        p,
        events.append,
    )
    (p / "results.json").write_text(
        json.dumps(dict(id=p.name, status="Complete", events=events))
    )
    print(events[-1])

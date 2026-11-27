"""Run metadata and immutable output locations."""
import importlib.metadata
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path


def new_run(directory, kind):
    name = f"{kind}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    path = Path(directory) / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{name: importlib.metadata.version(name) for name in
               ("tensorflow", "keras", "numpy", "scikit-learn", "pillow")}}

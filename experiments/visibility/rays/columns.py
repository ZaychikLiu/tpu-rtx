"""Record the largest error columns in each full image without changing scoring."""

from pathlib import Path
import sys


def build(root):
    for name in ("view", "near"):
        p = root / (name + ".py")
        text = p.read_text()
        old = "        examples=np.argwhere(bad)[:8].tolist(),"
        if text.count(old) != 1:
            raise ValueError("missing oracle")
        text = text.replace(
            old,
            old
            + """
        top_columns=sorted(
            [[j,int(n)] for j,n in enumerate(bad.sum(axis=0)) if n],
            key=lambda pair: (-pair[1], pair[0]))[:8],""",
        )
        compile(text, name, "exec")
        p.write_text(text)


if __name__ == "__main__":
    build(Path(sys.argv[1]))

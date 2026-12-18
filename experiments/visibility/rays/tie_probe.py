"""Generate a paired regression for duplicate coplanar triangles in an isolated checkout."""
import hashlib
from pathlib import Path
import sys

PIN="44dcdf106cdcf9af31b07cf1666837f2a5e1a6d73795a1cd01e1a957db01c43d"
before="            win = hit_t & (t_cand == min_t)"
after="""            # Shared edges and coincident triangles have a single material.
            tied = hit_t & (t_cand == min_t)
            lane = jax.lax.broadcasted_iota(jnp.int32, (1, LEAF_SIZE), 1)
            first = jnp.min(jnp.where(tied, lane, LEAF_SIZE), axis=1, keepdims=True)
            win = tied & (lane == first)"""


def changed(text):
    assert hashlib.sha256(text.encode()).hexdigest()==PIN and text.count(before)==1
    return text.replace(before,after)


def experiment(sweep, root, dest):
    import shutil
    target=Path(dest)
    target.mkdir()
    shutil.copytree(Path(root)/'tpu_mjx_render',target/'tpu_mjx_render',ignore=shutil.ignore_patterns('__pycache__'))
    kernel=target/'tpu_mjx_render/adapters/tpu_optix.py'
    kernel.write_text(changed(kernel.read_text()))
    new=hashlib.sha256(kernel.read_bytes()).hexdigest()
    fixture=Path(sweep).read_text()
    key='    return verts.reshape(-1, 3), faces.reshape(-1, 3), colors.reshape(-1, 3)'
    assert fixture.count(key)==1
    fixture=fixture.replace(key,'''    return verts.reshape(-1,3), np.repeat(faces.reshape(-1,3),2,axis=0), np.repeat(colors.reshape(-1,3),2,axis=0)''').replace('triangles=2*self.grid','triangles=4*self.grid')
    Path('original.py').write_text(fixture)
    (target/'fixed.py').write_text(fixture.replace(PIN,new))
    (target/'regular.py').write_text(Path(sweep).read_text().replace(PIN,new))


if __name__=='__main__':
    experiment(*sys.argv[1:])

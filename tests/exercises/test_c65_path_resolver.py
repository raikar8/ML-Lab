import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_level1_normalise():
    cd = m.cd
    assert cd("/", "a") == "/a" and cd("/a/b", "..") == "/a" and cd("/a/b", "../../..") == "/"
    assert cd("/a", "./b//c/.") == "/a/b/c" and cd("/a/b", "/x/../y") == "/y" and cd("/a", "") == "/a"
    assert cd("/", "..") == "/" and cd("/a/b", "c/../d/") == "/a/b/d" and cd("/", "///") == "/"


def test_level2_symlinks():
    cd = m.cd
    links = {"/a/link": "/x/y", "/x/y/rel": "../z", "/p": "q/r"}
    assert cd("/a", "link", links) == "/x/y"
    assert cd("/a", "link/f", links) == "/x/y/f"
    assert cd("/a/link", "..", links) == "/x"                  # cwd is resolved too (physical, like cd -P)
    assert cd("/", "a/link/..", links) == "/x"                 # physical: .. of the target
    assert cd("/", "a/link/rel/w", links) == "/x/z/w"           # chained, relative to the link's parent
    assert cd("/", "p", links) == "/q/r"
    assert cd("/", "a/linkx", links) == "/a/linkx"             # component-wise, not string-prefix


def test_level3_loops():
    with pytest.raises(RuntimeError):
        m.cd("/", "a", {"/a": "/b", "/b": "/a"})
    with pytest.raises(RuntimeError):
        m.cd("/", "s/t", {"/s": "s"})                           # /s -> /s
    deep = {f"/l{i}": f"/l{i + 1}" for i in range(m.MAX_LINKS)}
    assert m.cd("/", "l0", deep) == f"/l{m.MAX_LINKS}"          # exactly MAX_LINKS expansions is fine

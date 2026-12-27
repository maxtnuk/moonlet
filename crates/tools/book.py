"""Links that leave the book.

The pages in `docs/` link to other files of the repository with relative paths, as GitHub needs it. A web page has only the pages, so when
`mdbook build` calls this program, it turns these links into links to the repository, whose address is `git-repository-url` in `book.toml`.

    python3 crates/tools/book.py check     looks at the links in `book/` after `mdbook build`
"""

import json
import re
import subprocess
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from posixpath import dirname, join, normpath
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[2]
# a block of code, code in a line, or the address of a link; only the last has a group `to`
LINK = re.compile(r"^ *(?P<fence>```+).*?^ *(?P=fence)|(?P<tick>`+).*?(?P=tick)|(?<=\]\()(?P<to>[^)\s]+)", re.M | re.S)


def outside(text, file, repository):
    """The text of `file`, with other addresses for what is not in the book. All paths begin at the repository."""

    def address(m):
        to = m["to"]
        if to is None or urlsplit(to).scheme or to.startswith("#"):
            return m[0]
        path, mark, heading = to.partition("#")
        path = normpath(join(dirname(file), path))
        if path.startswith("docs/"):
            return to
        return f"{repository}/{'tree' if (ROOT / path).is_dir() else 'blob'}/main/{path}{mark}{heading}"

    return LINK.sub(address, text)


def chapters(items):
    for item in items:
        if isinstance(item, dict) and (chapter := item.get("Chapter")):
            yield chapter
            yield from chapters(chapter["sub_items"])


def preprocess(context, book):
    repository = context["config"]["output"]["html"]["git-repository-url"].rstrip("/")
    for c in chapters(book["items"]):
        if c["source_path"]:
            c["content"] = outside(c["content"], "docs/" + c["source_path"], repository)
    return book


class Page(HTMLParser):
    """What a page links to, and the places in it that a link can name."""

    def __init__(self, text):
        super().__init__()
        self.links, self.ids, self.base = [], set(), None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.ids.update(attrs[k] for k in ("id", "name") if attrs.get(k))
        if tag == "base":
            self.base = attrs["href"]
        else:
            self.links += [attrs[k] for k in ("href", "src") if attrs.get(k)]


def check(folder):
    """The dead links in the pages of `folder`, and how many there are of each kind."""
    html = tomllib.loads((ROOT / "book.toml").read_text())["output"]["html"]
    repository, site = html["git-repository-url"].rstrip("/"), html["site-url"]
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    tracked = set(listed.split("\0")) - {""}
    folders = {str(up) for f in tracked for up in Path(f).parents}
    pages = {str(p.relative_to(folder)): Page(p.read_text()) for p in sorted(folder.rglob("*.html"))}
    dead, count = [], {"in the book": 0, "to the repository": 0, "elsewhere, not checked": 0}
    # mdBook makes that one, and its link to itself
    pages.pop("404.html", None)
    for name, page in pages.items():
        for link in page.links:
            if link == repository or link.startswith(repository + "/"):
                count["to the repository"] += 1
                kind, _, path = link[len(repository) + 1 :].partition("/main/")
                path = unquote(path.partition("#")[0])
                if link.rstrip("/") != repository and path not in {"blob": tracked, "tree": folders}.get(kind, ()):
                    dead.append(f"{name}: {link}")
            elif urlsplit(link).scheme or link.startswith("//"):
                count["elsewhere, not checked"] += 1
            else:
                count["in the book"] += 1
                url = urlsplit(urljoin(urljoin(site + name, page.base or ""), link))
                file = unquote(url.path).removeprefix(site)
                file += "index.html" if file == "" or file.endswith("/") else ""
                there = url.path.startswith(site) and (folder / file).is_file()
                # `#at=step 2` is a moment of a plan and not a place
                place = url.fragment and not url.fragment.startswith("at=")
                if not there or place and file in pages and unquote(url.fragment) not in pages[file].ids:
                    dead.append(f"{name}: {link}")
    return dead, count, len(pages)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["supports", renderer]:
            sys.exit(renderer != "html")
        case []:
            json.dump(preprocess(*json.load(sys.stdin)), sys.stdout)
        case ["check", *folder] if len(folder) < 2:
            folder = Path(*folder) if folder else ROOT / "book"
            if not (folder / "index.html").is_file():
                sys.exit(f"{folder} has no index.html: run `mdbook build` first")
            dead, count, pages = check(folder)
            print(*dead, sep="\n", end="\n" if dead else "")
            print(f"{pages} pages, {len(dead)} dead links;", ", ".join(f"{n} {kind}" for kind, n in count.items()))
            sys.exit(bool(dead))
        case _:
            sys.exit(__doc__)

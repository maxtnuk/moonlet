"""The pages of `moonlet show --html` in the book.

`mdbook build` calls this program. In a document, a line such as

    <!-- page: all-reduce.html at step 4 -->

says where the book shows a page that the commands of the document make, with `moonlet show --html` or with `python`, and at which moment it
opens, if not at the one that the page chooses. Those commands can be in a comment `<!-- run: … -->`. So the commands of each document with such
a line are run, and the pages are written to `docs/pages/`, from where mdBook copies them. The line itself is not seen on GitHub. If a picture
follows it, the picture stands for the page there, and the book shows the page in its place.

In a block ```` ```console,wrap ````, long lines are broken, but not those of the code in an error: `^^^` would not be under its place.

A time in bold after the page, `**3.20 µs**` or `**step 2**`, becomes a link that moves the page to that moment.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from html import escape
from posixpath import dirname, relpath
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = "pages"
PLACE = re.compile(r"^<!-- page: ([\w-]+\.html)(?: at ([^>]+))? -->\n(?:!\[[^\]]*\]\([^)]*\)\n)?", re.M)
# commands that the reader does not see, and those of a block
HIDDEN = re.compile(r"^<!-- run:(.*?)-->\n", re.M | re.S)
COMMANDS = re.compile(r"^<!-- run:(?P<hidden>.*?)-->|^```console[^\n]*\n(?P<block>.*?)^```", re.M | re.S)
PYTHON = re.compile(r"^python ", re.M)
WRAPPED = re.compile(r"^```(\w+),wrap\n(.*?\n)```$", re.M | re.S)
# the lines with a bar that follow each other: `  | y = mlp(x)` and `  |     ^^^^^^`
CODE = re.compile(r"(?:^ +\|.*\n)+", re.M)
MOMENT = re.compile(r"\*\*(step \d+|\d+(?:\.\d+)? (?:s|ms|µs))\*\*")

STYLE = """<style>
.plan { margin: 1.5em 0; scroll-margin-top: 60px; }
.plan iframe { display: block; width: 100%; height: 1000px; border: 1px solid var(--table-border-color, #8888); border-radius: 8px; }
.plan figcaption { font-size: .8em; opacity: .8; margin-top: .4em; }
/* wider than the text, if there is room between the arrows to the next pages: without it, the page leaves out what runs between devices */
@supports (width: 1cqw) {
  .content { container-type: inline-size; }
  .plan { width: max(100%, min(1240px, 100cqw - 200px)); position: relative; left: 50%; transform: translateX(-50%); }
}
@media print { .plan { display: none; } }
</style>
"""

SCRIPT = """<script>
(() => {
  const root = document.documentElement, frames = [...document.querySelectorAll('.plan iframe:not([src])')], ready = new Set();
  const dark = () => ['coal', 'navy', 'ayu'].some(c => root.classList.contains(c));
  // the pages read the end of their address: which moment, and which colours
  const say = (frame, what) => {
    // the address is that of the link: mdBook writes it anew for the page that has all chapters
    const to = `${frame.closest('.plan').querySelector('a.alone').href}#${what}`;
    if (ready.has(frame)) frame.contentWindow.location.replace(to); else frame.src = to;
  };
  const colours = () => `theme=${dark() ? 'dark' : 'light'}`;
  // mdBook sets its colours while the pages load, and that must not take their first moment away
  const start = frame => (ready.has(frame) || !frame.dataset.at ? '' : `at=${frame.dataset.at}&`) + colours();
  for (const frame of frames) {
    say(frame, start(frame));
    frame.addEventListener('load', () => {
      ready.add(frame);
      try {
        // several plans would be too much for a frame that scrolls: one would see the first, and stop in it on the way down
        const inside = frame.contentDocument.body, most = inside.querySelector('#below.many') || innerWidth <= 860 ? Infinity : 2200;
        const fit = () => { frame.style.height = `${Math.min(inside.scrollHeight + 2, most)}px`; };
        new ResizeObserver(fit).observe(inside);
      } catch { /* opened as a file: a browser does not say how high the page is */ }
    });
  }
  new MutationObserver(() => frames.forEach(f => say(f, start(f)))).observe(root, { attributeFilter: ['class'] });
  document.addEventListener('click', ev => {
    const link = ev.target.closest?.('a.moment'), frame = link && frames.find(f => f.name === link.target);
    if (!frame || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    ev.preventDefault();
    say(frame, `${link.hash.slice(1)}&${colours()}`);
    const { top, bottom } = frame.getBoundingClientRect();
    if (top < 0 || bottom > innerHeight) frame.closest('.plan').scrollIntoView({ block: 'start', behavior: 'smooth' });
  });
})();
</script>
"""


def scrolled(block):
    """The block as HTML, in which each piece of code is an element of its own, so that its lines move together. Without code, it stays."""
    language, text = block[1], escape(block[2], quote=False)
    if not CODE.search(text):
        return block[0]
    # highlighting would take the elements away
    return f'<pre><code class="language-{language} wrap nohighlight">{CODE.sub(lambda m: f"<span>{m[0]}</span>", text)}</code></pre>'


def commands(text):
    """What the document types into its shell, up to its last page: what comes after it can take long, as `cargo build` does."""
    typed = []
    for part in COMMANDS.finditer(text):
        if part["hidden"] is not None:
            typed.append(part["hidden"].strip())
        # the output of a hidden command is a block without `$ `
        elif part["block"].startswith("$ "):
            output = False
            for line in part["block"].splitlines():
                if line.startswith("$ "):
                    typed.append(line[2:])
                    output = False
                elif line.startswith("> ") and not output:
                    typed[-1] += "\n" + line[2:]
                else:
                    # after it, `> ` is what a command such as `diff` prints
                    output = True
    last = max((n for n, command in enumerate(typed) if " --html " in command or PYTHON.search(command)), default=-1)
    return "\n".join(typed[: last + 1])


def made(text, names, moonlet):
    """The pages of these names, by the commands of the document. They run in a new folder that has the files of the repository."""
    with tempfile.TemporaryDirectory() as folder:
        for name in ["Cargo.toml", "Cargo.lock", "crates", "examples"]:
            Path(folder, name).symlink_to(ROOT / name)
        env = os.environ | {"PATH": f"{moonlet.parent}{os.pathsep}{os.environ['PATH']}"}
        run = subprocess.run(["bash", "-c", commands(text)], cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        there = {p.name: p.read_text() for p in Path(folder).glob("**/*.html")}
        if missing := [n for n in names if n not in there]:
            sys.exit(f"the commands did not make {', '.join(missing)}. They said:\n{run.stdout}")
        return {n: there[n] for n in names}


def shown(text, document, html):
    """The text with a frame for each of its pages, and with links to the moments."""
    to = relpath(PAGES, dirname(document) or ".")
    parts = PLACE.split(text)
    caption = "The page that <code>moonlet show --html</code> writes" if html else "The page that <code>plan.show</code> writes"
    out = [parts[0]]
    for name, at, after in zip(parts[1::3], parts[2::3], parts[3::3]):
        opens = f' data-at="{at.replace(" ", "%20")}"' if at else ""
        address, frame = f"{to}/{name}", name.removesuffix(".html")
        out.append(
            f'<figure class="plan"><iframe name="{frame}" title="What every device has, and when it does what"{opens} loading="lazy"></iframe>'
            f'<figcaption>{caption}. <a class="alone" href="{address}" target="_blank">Open it by itself</a></figcaption></figure>\n'
        )
        out.append(MOMENT.sub(lambda m: f'<a class="moment" href="{address}#at={m[1].replace(" ", "%20")}" target="{frame}"><strong>{m[1]}</strong></a>', after))
    return STYLE + "".join(out) + "\n" + SCRIPT


def check_python():
    """What `python` in a document needs. Without this, the error would be about a page that nobody has made."""
    try:
        said = subprocess.run(["python", "-c", "import numpy, moonlet.placement"], capture_output=True, text=True)
        why = said.stderr.strip().rpartition("\n")[2] if said.returncode else None
    except FileNotFoundError:
        why = "there is no command python"
    if why:
        sys.exit(f"the pages of plans need Python 3.14 as `python`, with NumPy and the package moonlet: {why}\nInstall them with: pip install numpy ./crates/frontend/python")


def chapters(items):
    for item in items:
        if isinstance(item, dict) and (chapter := item.get("Chapter")):
            yield chapter
            yield from chapters(chapter["sub_items"])


def tool():
    """The command `moonlet` of this repository, compiled if it is not yet."""
    build = ["cargo", "build", "-q", "--release", "--locked", "-p", "moonlet-tools", "--bin", "moonlet", "--message-format", "json-render-diagnostics"]
    said = subprocess.run(build, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if said.returncode:
        sys.exit("the pages of plans need the command moonlet, which could not be compiled")
    return next(Path(m["executable"]) for m in map(json.loads, said.stdout.splitlines()) if m.get("executable"))


def preprocess(context, book):
    folder = Path(context["root"], context["config"]["book"]["src"], PAGES)
    documents = [(c, [m[1] for m in PLACE.finditer(c["content"])]) for c in chapters(book["items"]) if c["source_path"]]
    documents = [(c, names) for c, names in documents if names]
    if any(PYTHON.search(commands(c["content"])) for c, _ in documents):
        check_python()
    pages, moonlet = {}, tool() if documents else None
    texts = [c["content"] for c, _ in documents]
    for c in chapters(book["items"]):
        c["content"] = WRAPPED.sub(scrolled, HIDDEN.sub("", c["content"]))
    with ThreadPoolExecutor(4) as threads:
        each = threads.map(lambda text, d: made(text, d[1], moonlet), texts, documents)
        for (c, names), text, new in zip(documents, texts, each):
            if twice := pages.keys() & set(names):
                sys.exit(f"{c['source_path']}: another document has a page {', '.join(twice)} too")
            pages |= new
            c["content"] = shown(c["content"], c["source_path"], " --html " in commands(text))
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.html"):
        if old.name not in pages:
            old.unlink()
    for name, page in pages.items():
        # `mdbook serve` builds again when a file changes
        if not (folder / name).exists() or (folder / name).read_text() != page:
            (folder / name).write_text(page)
    return book


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["supports", renderer]:
            sys.exit(renderer != "html")
        case []:
            json.dump(preprocess(*json.load(sys.stdin)), sys.stdout)
        case _:
            sys.exit(__doc__)

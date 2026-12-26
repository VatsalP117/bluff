"""Renders the puppet's art layers (transparent PNGs, 3 px per stage point) from the page's own SVG shapes."""
import subprocess
import tempfile
from pathlib import Path

A = Path(__file__).parent / "art"
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PIPS = {1: [4], 2: [0, 8], 3: [0, 4, 8], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8]}


def die(f, fill, ink):
    p = "".join(f'<circle cx="{4 + 52 * (0.23 + 0.27 * (i % 3))}" cy="{4 + 52 * (0.23 + 0.27 * (i // 3))}" r="5" fill="{ink}"/>' for i in PIPS[f])
    return (60, 60, f'<rect x="4" y="4" width="52" height="52" rx="11" fill="{fill}"/>{p}')


PUPPET = """<defs><linearGradient id="face" x1="0" x2="1"><stop offset="0" stop-color="#c98544"/><stop offset=".45" stop-color="#eeb975"/><stop offset="1" stop-color="#f6cb8e"/></linearGradient></defs>
<g transform="translate(-76,-40)"><path d="M118 480C118 392 160 362 222 362S330 392 330 480Z" fill="#a8231c"/><path d="M118 480C118 392 160 362 190 364C160 392 160 430 162 480Z" fill="#7f1611"/>
<circle cx="236" cy="412" r="8" fill="#ffd23f"/><circle cx="238" cy="444" r="8" fill="#ffd23f"/><path d="M198 336H246V372Q222 386 198 372Z" fill="#c98544"/>
<path d="M92 210C92 210 92 348 220 350C318 350 340 290 336 210Z" fill="url(#face)"/><path d="M262 318Q292 322 312 304" fill="none" stroke="#6b3410" stroke-width="6" stroke-linecap="round"/>
<circle cx="238" cy="292" r="17" fill="#e07a4b" opacity=".55"/><ellipse cx="282" cy="240" rx="17" ry="20" fill="#fff6e4"/>
<path d="M130 262C108 262 108 304 134 302" fill="#d99a57" stroke="#a86c33" stroke-width="4"/>
<path d="M88 210C84 96 130 52 214 52S344 96 340 210Z" fill="#d8fff5" fill-opacity=".13" stroke="#d8fff5" stroke-width="4"/>
<path d="M112 170C114 118 140 88 176 76" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" opacity=".55"/><rect x="82" y="203" width="264" height="15" rx="7" fill="#a86c33"/></g>"""
folds = "".join(f'<rect x="{x}" width="14" height="540" fill="#7f1611"/>' for x in range(30, 960, 48))
L = {
    "puppet": (280, 440, PUPPET),
    "cup": (80, 76, '<path d="M14 6H62L72 66H4Z" fill="#7a3d17"/><path d="M14 6H28L22 66H4Z" fill="#94501f"/><rect x="1" y="62" width="74" height="10" rx="5" fill="#5c2b0f"/>'),
    "bubble": (340, 180, '<path d="M24 4H316A18 18 0 0 1 334 22V126A18 18 0 0 1 316 144H64L24 176 34 144H24A18 18 0 0 1 6 126V22A18 18 0 0 1 24 4Z" fill="#fff6e4"/>'),
    "stage": (960, 540, '<defs><radialGradient id="s" cx=".34" cy=".38" r=".75"><stop offset="0" stop-color="#2f8279"/><stop offset="1" stop-color="#0a3131"/></radialGradient></defs><rect width="960" height="540" fill="url(#s)"/>'),
    "floor": (960, 70, '<path d="M0 0H960V70H0Z" fill="#c98a4b"/><path d="M0 0H960V8H0Z" fill="#e5a865"/><path d="M100 70 190 0M360 70 390 0M620 70 590 0M880 70 790 0" stroke="#a86c33" stroke-width="3"/>'),
    "curtain": (960, 540, f'<rect width="960" height="540" fill="#a8231c"/>{folds}<rect y="528" width="960" height="12" fill="#ffd23f"/>'),
    **{f"die{f}": die(f, "#fff6e4", "#2a1208") for f in range(1, 7)},
    "red4": die(4, "#a8231c", "#fff6e4"),
}
import sys
for name, (w, h, body) in L.items():
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    with tempfile.TemporaryDirectory() as t:
        s = Path(t) / "a.html"
        s.write_text(f'<style>html,body{{margin:0;background:transparent}}svg{{display:block}}</style><svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{body}</svg>')
        out = A / f"{name}.png"
        p = subprocess.Popen([CH, "--headless=new", f"--user-data-dir={t}/p", "--hide-scrollbars", "--default-background-color=00000000", "--force-device-scale-factor=3", f"--window-size={max(w, 500)},{max(h, 200)}", f"--screenshot={out}", f"file://{s}"], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        try:
            p.wait(25)
        except subprocess.TimeoutExpired:
            p.kill()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-vf", f"crop={w * 3}:{h * 3}:0:0", "-update", "1", "-frames:v", "1", A / f"{name}_.png"], check=True)
    (A / f"{name}_.png").rename(out)

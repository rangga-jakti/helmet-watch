"""Assemble showcase v6 from already annotated segments.

Order: forward road POV in Indonesia with a confirmed no-helmet event, quiet Indonesia road, dense Jakarta traffic,
then the stock violator clip with its evidence card. The violator clip is
labelled as stock footage, not Jakarta. No reprocessing, segments only.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
OUT = DEMO / "helmet-watch-showcase-v6.mp4"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# Bottom caption bar of the annotated segments sits at y=675..720.
RELABEL = (
    "drawbox=x=0:y=672:w=1280:h=48:color=0x0d1620:t=fill,"
    f"drawtext=fontfile={FONT}:fontsize=19:fontcolor=white:x=18:y=686:"
    "text='Stock clip, not Jakarta. Event only after majority no-helmet votes.'"
)
EVIDENCE_LABEL = (
    f"drawtext=fontfile={FONT}:fontsize=20:fontcolor=0x9fd8a8:x=40:y=120:"
    "text='From the stock clip above, not Jakarta.'"
)


def run(args):
    subprocess.run(args, check=True)


def main():
    tmp = ROOT / "demo" / "showcase-v6-tmp"
    tmp.mkdir(exist_ok=True, parents=True)
    parts = []

    def cut(src, name, start=None, dur=None, vf=None):
        dst = tmp / name
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if start is not None:
            cmd += ["-ss", str(start)]
        cmd += ["-i", str(src)]
        if dur is not None:
            cmd += ["-t", str(dur)]
        filters = [f for f in [vf] if f]
        filters.append("fps=10,format=yuv420p")
        cmd += ["-vf", ",".join(filters), "-an", "-c:v", "libx264",
                "-crf", "24", "-preset", "medium", str(dst)]
        run(cmd)
        parts.append(dst)

    cut(DEMO / "road-pov-indonesia-v6/road-pov-indonesia-annotated.mp4", "1-road-pov.mp4")
    cut(DEMO / "jakarta-v3/quiet-annotated.mp4", "2-quiet.mp4",
        start=1.25, dur=4.5)
    cut(DEMO / "jakarta-v3/dense-annotated.mp4", "3-dense.mp4")
    cut(DEMO / "quiet-violator/violator-annotated.mp4", "4-violator.mp4",
        vf=RELABEL)
    # Evidence card lives at 12.7s..14.7s inside showcase v2.
    cut(DEMO / "helmet-watch-showcase-v2.mp4", "5-evidence.mp4",
        start=12.7, dur=2.5, vf=EVIDENCE_LABEL)

    listing = tmp / "concat.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c", "copy", "-movflags", "+faststart",
         str(OUT)])
    print(OUT)


if __name__ == "__main__":
    main()

"""Create a separate Brush build tree with the photo supervision extension."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def splice(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Expected one Brush integration point at {old!r}")
    return code.replace(old, new)


def train(code):
    code = splice(code, "pub struct SplatTrainer {", """pub struct SplatTrainer {
    stereo: Option<crate::stereo::Stereo>,""")
    code = splice(code, "            config: config.clone(),", """            config: config.clone(),
            stereo: crate::stereo::Stereo::load(device).expect("verified photo targets"),""")
    code = splice(code, "        let mut splats = splats;", """        let photo_sheets = self.stereo.is_some();
        if photo_sheets {
            assert!(
                batch.alpha_is_mask && batch.has_alpha(),
                "expected a photo confidence map"
            );
            if iter == 0 {
                eprintln!("photo sheet confidence enabled");
            }
        }
        let mut splats = splats;""")
    code = splice(code, "                if batch.alpha_is_mask {", """                if photo_sheets {
                    let pred_alpha = pred_image.clone().slice(s![.., .., 3..4]);
                    let observed = alpha_input.clone() * alpha_input.clone();
                    total_err * alpha_input
                        + (1.0f32 - pred_alpha).abs() * observed * self.config.match_alpha_weight
                } else if batch.alpha_is_mask {""")
    return splice(code, '        let mut grads = trace_span!("Backward pass")',
                  """        let loss = match self.stereo.as_ref().and_then(|s| s.loss(iter, &splats)) {
            Some(depth) => loss + depth,
            None => loss,
        };

        let mut grads = trace_span!("Backward pass")""")


def prepare(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Select a new build folder outside the original Brush source")
    sub = Path("crates/brush-train")
    read = lambda f: (src / sub / f).read_text(encoding="utf-8")
    notice = "// Modified by Jinggou for photo depth and confidence supervision.\n"
    updates = {
        "src/lib.rs": notice + splice(read("src/lib.rs"), "mod stats;", "mod stats;\nmod stereo;"),
        "src/train.rs": notice + train(read("src/train.rs")),
        "Cargo.toml": "# Modified by Jinggou for photo supervision.\n" + splice(
            read("Cargo.toml"), "serde.workspace = true", "serde.workspace = true\nserde_json.workspace = true"
        ),
    }
    if (src / sub / "src/stereo.rs").exists():
        raise ValueError("Use a clean Brush source directory")
    dst.mkdir(parents=True)
    for name in ("Cargo.toml", "Cargo.lock", "LICENSE", "NOTICE", "README.md", "cubecl.toml",
                 "brush_blueprint.rbl", ".cargo", "crates", "examples"):
        original = src / name
        if original.is_dir():
            shutil.copytree(original, dst / name, ignore=shutil.ignore_patterns("target", ".git"))
        elif original.is_file():
            shutil.copy2(original, dst / name)
    for name, contents in updates.items():
        (dst / sub / name).write_text(contents, encoding="utf-8")
    shutil.copy2(HERE / "stereo.rs", dst / sub / "src/stereo.rs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)

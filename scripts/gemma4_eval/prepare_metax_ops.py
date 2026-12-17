"""Stage selected Gemma 4 operators from the team branches without switching the submodule."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STABLE = "fee8bdd5db4c6cff61b9e45002edb59a63d38dcc"
DWP = "5b0886b81db7d6978ca8ee511952107d70076938"
GJL = "adfd7b800199b51da58e56f83c394279a89a73fc"

# Use the actual team implementations. The engine retains its TP weight views.
SOURCES = {
    DWP: [
        "src/base/routed_experts.h",
        "src/native/cuda/metax/float_transform.cuh",
        "src/native/cuda/metax/ops/cast",
        "src/native/cuda/metax/ops/routed_experts",
        "src/native/cuda/metax/ops/clip",
        "src/native/cuda/metax/ops/softplus",
        "tests/test_clip.py",
        "tests/test_softplus.py",
        "tests/test_routed_experts.py",
    ],
    GJL: [
        "src/base/gelu_tanh_and_mul.h",
    ],
}


def prepare(
    src: Path, output: Path, *, fast_router: bool = False, expert_parallel: bool = False
):
    def git(*args, data=None):
        return subprocess.run(
            ["git", "-C", str(src), *args],
            check=True,
            input=data,
            stdout=subprocess.PIPE,
        ).stdout

    if git("rev-parse", "HEAD").decode().strip() != STABLE:
        raise ValueError(f"Expected the stable-infra InfiniOps checkout {STABLE}")
    parts = []
    for commit, paths in SOURCES.items():
        if subprocess.run(
            ["git", "-C", str(src), "cat-file", "-e", f"{commit}^{{commit}}"],
            stderr=subprocess.DEVNULL,
        ).returncode:
            raise ValueError(
                "Fetch origin dev-dwp dev-gjl in InfiniOps before preparing the overlay"
            )
        parts.append(
            git(
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--binary",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                STABLE,
                commit,
                "--",
                *paths,
            )
        )

    # The provider patch includes the shared dev-gjl kernel with the repository's
    # clang-format 21 layout and non-throwing metadata error handling.
    parts.append((ROOT / "patches/infiniops/metax-gelu-provider.patch").read_bytes())
    parts.append(
        (ROOT / "patches/infiniops/residual-add-scale-metax.patch").read_bytes()
    )
    if fast_router:
        parts.append((ROOT / "patches/infiniops/metax-top8.patch").read_bytes())
    # Extend the selected DWP provider with an optional global-to-local map.
    if expert_parallel:
        parts.append((ROOT / "patches/infiniops/metax-expert-map.patch").read_bytes())
    patch = b"".join(parts).replace(b"\r\n", b"\n")
    git("apply", "--check", "-", data=patch)
    profile = json.loads(
        (ROOT / "docs/ops_metax_gemma4.json").read_text(encoding="utf-8")
    )
    for op in (
        "cast",
        "clip",
        "softplus",
        "routed_experts",
        "gelu_tanh_and_mul",
        "residual_add_scale",
    ):
        profile[op] = {"implementations": [0]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "team-metax.patch").write_bytes(patch)
    (output / "team-metax.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ops-src",
        type=Path,
        default=ROOT / "third_party/InfiniCore/submodules/InfiniOps",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--fast-router",
        action="store_true",
        help="Use the C550 BF16 router specialization for top-8 over 128 experts",
    )
    parser.add_argument(
        "--expert-parallel",
        action="store_true",
        help="Build the MetaX RoutedExperts interface with an optional expert_map",
    )
    args = parser.parse_args()
    prepare(
        args.ops_src,
        args.output,
        fast_router=args.fast_router,
        expert_parallel=args.expert_parallel,
    )

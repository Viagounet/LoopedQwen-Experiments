"""Versions the Modal images install; one place, so the runs of a comparison share them.

They follow verl's own lock file at ``VERL_COMMIT``: the SGLang patch was written against
the v1.0.0 tag and must not be applied to another release.
"""

PYTHON = "3.12"
TORCH = "2.14.1"
TRANSFORMERS = "5.24.1"
DATASETS = "5.2.0"
ACCELERATE = "1.14.0"
MATPLOTLIB = "3.11.0"
FLASH_LINEAR_ATTENTION = "0.5.2"
SGLANG = "1.0.0"
UV = "0.11.16"

VERL_REPO = "https://github.com/verl-project/verl.git"
VERL_COMMIT = "8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3"

SGLANG_PATCH = f"sglang-v{SGLANG}-qwen3_5-loop.patch"

HF_PACKAGES = (
    f"torch=={TORCH}", f"transformers=={TRANSFORMERS}", f"accelerate=={ACCELERATE}",
    f"datasets=={DATASETS}", f"matplotlib=={MATPLOTLIB}", f"flash-linear-attention=={FLASH_LINEAR_ATTENTION}",
)


def patch_command(patch_path: str, python: str = "python") -> str:
    """Shell command applying the loop patch to the installed SGLang wheel (fails on any mismatch)."""
    site = f"$({python} -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')"
    return f"patch --batch --forward --fuzz=0 -p2 -d \"{site}\" < {patch_path}"

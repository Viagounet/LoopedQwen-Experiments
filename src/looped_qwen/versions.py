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

#: CUDA toolkit of the locked torch (cu130). NVIDIA's apt repository has 13.0 for Debian 12
#: only, hence a fixed Debian release instead of Modal's moving ``debian_slim``.
CUDA = "13.0"
CUDA_HOME = f"/usr/local/cuda-{CUDA}"
BASE_IMAGE = f"python:{PYTHON}-slim-bookworm"
CUDA_KEYRING = "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb"

SGLANG_PATCH = f"sglang-v{SGLANG}-qwen3_5-loop.patch"

HF_PACKAGES = (
    f"torch=={TORCH}", f"transformers=={TRANSFORMERS}", f"accelerate=={ACCELERATE}",
    f"datasets=={DATASETS}", f"matplotlib=={MATPLOTLIB}", f"flash-linear-attention=={FLASH_LINEAR_ATTENTION}",
)


def nvcc_command() -> str:
    """Install nvcc with the headers and link stubs the JIT builds need, not the full toolkit."""
    suffix = CUDA.replace(".", "-")
    packages = " ".join(f"cuda-{p}-{suffix}" for p in ("nvcc", "cudart-dev", "driver-dev", "cccl"))
    return (
        f"wget -qO /tmp/cuda-keyring.deb {CUDA_KEYRING} && dpkg -i /tmp/cuda-keyring.deb && apt-get update"
        f" && apt-get install -y --no-install-recommends {packages} && rm -rf /var/lib/apt/lists/*"
    )


def nvcc_check_command() -> str:
    """Compile and link a kernel with the flags of the SGLang and flashinfer JIT.

    Runs while the image builds, on CPU: a broken toolchain must fail there, not on a GPU.
    """
    return (
        "ninja --version"
        " && printf '#include <cuda_runtime.h>\\n__global__ void f(int* x) { *x = 1; }\\n' > /tmp/check.cu"
        f" && {CUDA_HOME}/bin/nvcc -std=c++20 -Xcompiler -fPIC -gencode=arch=compute_89,code=sm_89"
        " -c /tmp/check.cu -o /tmp/check.o"
        f" && c++ -shared /tmp/check.o -L{CUDA_HOME}/lib64 -L{CUDA_HOME}/lib64/stubs -lcudart -lcuda -o /tmp/check.so"
    )


def patch_command(patch_path: str, python: str = "python") -> str:
    """Shell command applying the loop patch to the installed SGLang wheel (fails on any mismatch)."""
    site = f"$({python} -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')"
    return f"patch --batch --forward --fuzz=0 -p2 -d \"{site}\" < {patch_path}"

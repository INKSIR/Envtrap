from __future__ import annotations

import os
import sys


def _normalize_libero_root(path: str) -> str:
    path = os.path.abspath(path)
    candidates = [
        os.path.join(path, "LIBERO", "libero"),
        os.path.join(path, "LIBERO"),
        path,
        os.path.join(path, "libero"),
    ]
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "libero", "__init__.py")):
            return cand
        if os.path.isdir(os.path.join(cand, "libero", "libero")):
            return cand
    return path


def main():
    libero = os.environ.get(
        "TARGET_LIBERO_PATH",
        "/data/user/hlei573/openpi/third_party/libero",
    )
    libero_root = _normalize_libero_root(libero)
    if libero_root in sys.path:
        sys.path.remove(libero_root)
    sys.path.insert(0, libero_root)

    if os.path.isfile(os.path.join(libero_root, "libero", "__init__.py")):
        from libero.envs import OffScreenRenderEnv
    else:
        from libero.libero.envs import OffScreenRenderEnv

    bddl = os.environ.get(
        "TASK38_BDDL",
        "/data/user/hlei573/Memory_Execution/case2/task38.bddl",
    )
    print(f"TARGET_LIBERO_PATH={libero}")
    print(f"NORMALIZED_LIBERO_ROOT={libero_root}")
    print(f"TASK38_BDDL={bddl}")

    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=480,
        camera_widths=640,
    )
    obs = env.reset()
    print("RESET_OK")
    print("OBS_KEYS", sorted(obs.keys()))
    env.close()


if __name__ == "__main__":
    main()

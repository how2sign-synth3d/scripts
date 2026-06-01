"""Overlay SMPL-H mesh on a single frame from a ``data.npz`` file.

Reads the per-frame parameters and PNG bytes produced by
``convert_sx_to_npz.py``, picks one frame by index, renders the SMPL-H mesh
with ``pyrender`` and alpha-blends it onto the decoded RGB image.

The script is intentionally self-contained: it mirrors the
``smpl_numpy`` and SMPL-H download helpers used by
``publication-cmu-registrations/scripts/vis_fit.py`` verbatim so it runs
standalone, while pointing ``DEFAULT_SMPLH_NPZ`` at the model already
downloaded by ``vis_fit.py`` to avoid a second MANO download.
"""
import argparse
import getpass
import hashlib
import importlib.util
import netrc
import os
import http.cookiejar
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Optional

os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['MESA_GL_VERSION_OVERRIDE'] = '4.5'
os.environ['MESA_GLSL_VERSION_OVERRIDE'] = '450'
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'

import cv2
import numpy as np
import pyrender
from transformations import rotation_matrix
import trimesh

# `smpl_numpy.py` is a single standalone file from microsoft/SynthMoCap.
# Rather than vendoring or cloning the repo, fetch it once at a pinned
# commit, verify its checksum, cache it next to this script, and import it.
SMPL_NUMPY_COMMIT = "bfe25747f589e7573800d465da2526fbc0ea9f4b"
SMPL_NUMPY_URL = (
    f"https://raw.githubusercontent.com/microsoft/SynthMoCap/"
    f"{SMPL_NUMPY_COMMIT}/smpl_numpy.py"
)
SMPL_NUMPY_SHA256 = (
    "5dc6a0c0905849cb6631447c7296881e1e905e6f74559276ef3f78ab24047bed"
)
SMPL_NUMPY_CACHE = (
    Path(__file__).parent / ".cache" / f"smpl_numpy_{SMPL_NUMPY_COMMIT[:12]}.py"
)


def _load_smpl_numpy():
    if not SMPL_NUMPY_CACHE.exists():
        SMPL_NUMPY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SMPL_NUMPY_URL) as resp:
            data = resp.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != SMPL_NUMPY_SHA256:
            raise RuntimeError(
                f"smpl_numpy.py checksum mismatch: expected "
                f"{SMPL_NUMPY_SHA256}, got {digest}"
            )
        SMPL_NUMPY_CACHE.write_bytes(data)

    spec = importlib.util.spec_from_file_location("smpl_numpy", SMPL_NUMPY_CACHE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smpl_numpy"] = mod
    spec.loader.exec_module(mod)
    return mod


SMPL = _load_smpl_numpy().SMPL

# ---------------------------------------------------------------------------
# SMPL-H model download
# ---------------------------------------------------------------------------
MANO_HOST = "mano.is.tue.mpg.de"
SMPLH_DOWNLOAD_URL = (
    "https://download.is.tue.mpg.de/download.php"
    "?domain=mano&resume=1&sfile=smplh.tar.xz"
)
# Fill in after first verified download to lock the artifact:
SMPLH_TAR_SHA256: Optional[str] = None

SMPLH_DIR = Path(__file__).parent / "smplh"
SMPLH_MODEL_PATH = SMPLH_DIR / "neutral" / "model.npz"


def _smplh_credentials() -> tuple[str, str]:
    """Resolve MANO credentials from env, ``~/.netrc``, or an interactive prompt."""
    user = os.environ.get("MANO_USERNAME")
    pw = os.environ.get("MANO_PASSWORD")
    if user and pw:
        return user, pw
    try:
        auth = netrc.netrc().authenticators(MANO_HOST)
        if auth and auth[2]:
            return auth[0], auth[2]
    except (FileNotFoundError, netrc.NetrcParseError):
        pass
    user = input(f"Username for https://{MANO_HOST}/: ")
    pw = getpass.getpass(f"Password for https://{MANO_HOST}/: ")
    return user, pw


def _download_post(url: str, dest: Path, data: bytes) -> None:
    """POST ``data`` to ``url`` and stream the response into ``dest`` atomically.

    The MPI login flow needs the POST to be sent to the same URL that the
    browser hits, with realistic headers and the session cookie preserved
    across the server's redirect to the actual file. ``urllib`` alone tends
    to lose the cookie or trip a referer check; ``curl`` (when available)
    replicates the wget-based flow that is known to work, so we prefer it.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if curl is not None:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                curl,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "-b", "",
                "--user-agent", "publication-cmu-registrations/1.0",
                "--data", data.decode("ascii"),
                "--output", str(tmp_path),
                url,
            ]
            import subprocess
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"curl failed downloading {url}: {exc}"
                ) from exc
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        tmp_path.replace(dest)
        return

    cookies = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(cookies)
    )
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) "
                "publication-cmu-registrations/1.0"
            ),
            "Accept": "*/*",
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": url,
            "Origin": f"https://{urllib.parse.urlsplit(url).netloc}",
        },
        method="POST",
    )
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with opener.open(req, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"Download failed: HTTP {resp.status} from {url}"
                    )
                shutil.copyfileobj(resp, tmp, length=1 << 20)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    tmp_path.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    """``tar.extractall`` with path-traversal protection."""
    dest = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not str(target).startswith(str(dest) + os.sep) and target != dest:
            raise RuntimeError(f"Refusing unsafe tar member: {m.name}")
    if hasattr(tarfile, "data_filter"):
        tar.extractall(dest, filter="data")
    else:
        tar.extractall(dest)


def _download_smplh() -> None:
    user, pw = _smplh_credentials()
    body = urllib.parse.urlencode(
        {"username": user, "password": pw}
    ).encode("ascii")
    archive = SMPLH_DIR / "smplh.tar.xz"
    print(f"Downloading SMPL-H to {archive} ...")
    try:
        _download_post(SMPLH_DOWNLOAD_URL, archive, body)
    except Exception as exc:
        raise RuntimeError(
            "SMPL-H download failed; check credentials/network."
        ) from exc

    with archive.open("rb") as fd:
        magic = fd.read(6)
    if magic != b"\xfd7zXZ\x00":
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            f"SMPL-H download did not return an xz archive (got {magic!r}). "
            f"This usually means your https://{MANO_HOST}/ credentials were "
            "rejected. Verify MANO_USERNAME / MANO_PASSWORD (or your ~/.netrc "
            "entry) and that you have accepted the SMPL-H license on the "
            "website."
        )

    if SMPLH_TAR_SHA256 is not None:
        got = _sha256(archive)
        if got != SMPLH_TAR_SHA256:
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                f"SMPL-H checksum mismatch: expected {SMPLH_TAR_SHA256}, got {got}"
            )

    try:
        with tarfile.open(archive, mode="r:xz") as tar:
            _safe_extract(tar, SMPLH_DIR)
    finally:
        archive.unlink(missing_ok=True)
    print(f"Extracted SMPL-H into {SMPLH_DIR}")


@lru_cache(maxsize=1)
def _get_smplh(model_path: Path = SMPLH_MODEL_PATH):
    """Return a cached ``SMPL`` instance, downloading the model if necessary."""
    if not model_path.exists():
        if model_path == SMPLH_MODEL_PATH:
            _download_smplh()
        if not model_path.exists():
            raise FileNotFoundError(
                f"SMPL-H model not found at {model_path}. "
                f"Download it from https://{MANO_HOST}/ or set MANO_USERNAME / "
                f"MANO_PASSWORD to let this script download it automatically."
            )
    return SMPL(model_path)


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------
DEFAULT_NPZ_PATH = Path(__file__).parent / "data.npz"
# Reuse the model already downloaded by the sibling vis_fit.py to avoid a
# second MANO download. Falls back to the local download flow if absent.
_SIBLING_SMPLH = Path(
    "/home/stephanhuber/src/publication-cmu-registrations/scripts/smplh/"
    "neutral/model.npz"
)
DEFAULT_SMPLH_NPZ = _SIBLING_SMPLH if _SIBLING_SMPLH.exists() else SMPLH_MODEL_PATH
DEFAULT_OUT_PATH: Optional[Path] = None
DEFAULT_FRAME_IDX = 0
DEFAULT_ALPHA = 0.7
DEFAULT_MODE = "mesh"  # "mesh" or "vertices"
DEFAULT_VERTEX_RADIUS = 1
DEFAULT_VERTEX_COLOR_BGR = (255, 0, 0)  # blue in BGR


def _project_points(
    points_world: np.ndarray,
    camera_to_world: np.ndarray,
    camera_to_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world-space points to pixel coordinates.

    Uses pyrender's camera-local convention (+Y up, -Z forward) with an
    OpenCV pinhole intrinsics matrix.

    Returns:
        ``(uv, in_front)`` where ``uv`` is ``(N, 2)`` float pixel coords and
        ``in_front`` is an ``(N,)`` bool mask of points in front of the camera.
    """
    world_to_camera = np.linalg.inv(camera_to_world)
    p_h = np.concatenate(
        [points_world, np.ones((points_world.shape[0], 1))], axis=1
    )
    p_cam = p_h @ world_to_camera.T
    x = p_cam[:, 0]
    y = -p_cam[:, 1]
    z = -p_cam[:, 2]
    in_front = z > 1e-6
    z_safe = np.where(in_front, z, 1.0)
    fx, fy = camera_to_image[0, 0], camera_to_image[1, 1]
    cx, cy = camera_to_image[0, 2], camera_to_image[1, 2]
    u = fx * x / z_safe + cx
    v = fy * y / z_safe + cy
    return np.stack([u, v], axis=1), in_front


def vis_overlay_npz(
    npz_path: Path,
    out_path: Optional[Path] = DEFAULT_OUT_PATH,
    smplh_npz: Path = DEFAULT_SMPLH_NPZ,
    frame_idx: int = DEFAULT_FRAME_IDX,
    alpha: float = DEFAULT_ALPHA,
    mode: str = DEFAULT_MODE,
    vertex_radius: int = DEFAULT_VERTEX_RADIUS,
    vertex_color_bgr: tuple = DEFAULT_VERTEX_COLOR_BGR,
) -> Path:
    """Render an SMPL-H overlay for a single frame from ``data.npz``.

    Args:
        npz_path: Path to the NPZ produced by ``convert_sx_to_npz.py``.
            Expected keys: ``betas`` (N,16), ``thetas`` (N,52,3),
            ``translations`` (N,3), ``camera_to_world`` (N,4,4),
            ``camera_to_image`` (N,3,3), ``camera_heights`` (N,),
            ``camera_widths`` (N,), ``names`` (N,), plus either
            ``image_bytes`` (concatenated uint8 PNG payload) and
            ``image_offsets`` (N+1 int64 offsets) for the new schema, or a
            legacy ``images`` (N,) object array of 1-D uint8 PNG arrays.
        out_path: Output PNG path. If ``None``, defaults to
            ``<script_dir>/out_vis/<name>_overlay.png``.
        smplh_npz: Path to the SMPL-H neutral model ``.npz``.
        frame_idx: Index of the frame to render.
        alpha: Mesh opacity in ``[0, 1]`` (only used when ``mode='mesh'``).
        mode: ``'mesh'`` to render the SMPL-H mesh via pyrender,
            ``'vertices'`` to project the mesh vertices and draw them as
            small dots on top of the original image, or ``'none'`` to write
            the original frame with no overlay.
        vertex_radius: Pixel radius of vertex markers (``mode='vertices'``).
        vertex_color_bgr: BGR color of vertex markers (``mode='vertices'``).

    Returns:
        The path that was written.
    """
    if mode not in {"mesh", "vertices", "none"}:
        raise ValueError(
            f"mode must be 'mesh', 'vertices', or 'none', got {mode!r}"
        )
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    n = int(data["names"].shape[0])
    if not 0 <= frame_idx < n:
        raise IndexError(
            f"frame_idx={frame_idx} out of range [0, {n})"
        )

    name = str(data["names"][frame_idx])
    camera_width = int(data["camera_widths"][frame_idx])
    camera_height = int(data["camera_heights"][frame_idx])
    camera_to_world = np.asarray(data["camera_to_world"][frame_idx], dtype=np.float64)
    camera_to_image = np.asarray(data["camera_to_image"][frame_idx], dtype=np.float64)

    if "image_bytes" in data.files and "image_offsets" in data.files:
        offsets = data["image_offsets"]
        png_bytes = data["image_bytes"][offsets[frame_idx]:offsets[frame_idx + 1]]
    else:
        # Legacy NPZ schema: object array of per-frame uint8 PNG arrays.
        png_bytes = data["images"][frame_idx]
    original_img = cv2.imdecode(png_bytes, cv2.IMREAD_COLOR)
    if original_img is None:
        raise RuntimeError(f"cv2.imdecode failed for frame {frame_idx} ({name})")
    if original_img.shape[:2] != (camera_height, camera_width):
        raise RuntimeError(
            f"Decoded image shape {original_img.shape[:2]} does not match "
            f"camera ({camera_height}, {camera_width}) for frame {name}"
        )

    if out_path is None:
        out_dir = Path(__file__).parent / "out_vis"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}_overlay.png"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing overlay to {out_path}")

    if mode == "none":
        cv2.imwrite(str(out_path), original_img)
        print(f"Saved frame to {out_path}")
        return out_path

    smplh = _get_smplh(smplh_npz)

    beta = np.asarray(data["betas"][frame_idx])
    try:
        smplh.beta = beta
    except Exception as exc:
        shape_dim = getattr(smplh, "shape_dim", 10)
        print(
            f"Full betas ({beta.shape}) rejected by SMPL-H ({exc}); "
            f"falling back to first {shape_dim} dims."
        )
        smplh.beta = beta[:shape_dim]
    smplh.theta = np.asarray(data["thetas"][frame_idx])
    smplh.translation = np.asarray(data["translations"][frame_idx])

    if mode == "vertices":
        # Project SMPL-H vertices into the image and draw them as small dots
        # on top of the original frame. No pyrender pass is needed.
        verts_world = np.asarray(smplh.vertices, dtype=np.float64)
        uv, in_front = _project_points(
            verts_world, camera_to_world, camera_to_image
        )
        result_img = original_img.copy()
        h, w = result_img.shape[:2]
        uv_round = np.round(uv).astype(np.int64)
        valid = (
            in_front
            & (uv_round[:, 0] >= 0)
            & (uv_round[:, 0] < w)
            & (uv_round[:, 1] >= 0)
            & (uv_round[:, 1] < h)
        )
        if vertex_radius <= 0:
            result_img[uv_round[valid, 1], uv_round[valid, 0]] = vertex_color_bgr
        else:
            for u, v in uv_round[valid]:
                cv2.circle(
                    result_img,
                    (int(u), int(v)),
                    vertex_radius,
                    vertex_color_bgr,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
        cv2.imwrite(str(out_path), result_img)
        print(f"Saved overlay to {out_path}")
        return out_path

    # Mesh. ``vis_fit.py`` scales vertices by 100 (m -> cm) because its
    # ``camera_to_world`` is authored in cm. Our NPZ keeps the dataset's meters
    # convention (translations and camera positions ~ O(1)), so no scaling
    # is applied here.
    mesh_pyrender = pyrender.Mesh.from_trimesh(
        trimesh.Trimesh(smplh.vertices, smplh.triangles, process=False),
        smooth=True,
    )
    mesh_pyrender.primitives[0].material.roughnessFactor = 0.6
    mesh_pyrender.primitives[0].material.alphaMode = "BLEND"
    mesh_pyrender.primitives[0].material.baseColorFactor = [0.0, 0.0, 1.0, 1.0]

    # Camera. The NPZ already stores ``camera_to_world`` and
    # ``translations`` in a Y-up world (the converter applies a Z-up -> Y-up
    # rotation), matching SMPL-H and pyrender. The camera-local frame is
    # Y-up / -Z-forward, also matching pyrender, so the pose can be used
    # as-is.
    camera_matrix = camera_to_world
    camera_pr = pyrender.IntrinsicsCamera(
        cx=camera_to_image[0, 2],
        cy=camera_to_image[1, 2],
        fx=camera_to_image[0, 0],
        fy=camera_to_image[1, 1],
        znear=0.05,
        zfar=20.0,
        name="cam",
    )
    camera_node = pyrender.Node(camera=camera_pr, matrix=camera_matrix)

    # Lights
    key_light = pyrender.DirectionalLight(color=np.ones(3), intensity=4.0)
    R1 = rotation_matrix(np.radians(25), [0, 1, 0])
    R2 = rotation_matrix(np.radians(-30), [1, 0, 0])
    key_pose = camera_matrix.dot(R1.dot(R2))

    back_light = pyrender.DirectionalLight(color=np.ones(3), intensity=1.0)
    R1 = rotation_matrix(np.radians(-150), [0, 1, 0])
    back_pose = camera_matrix.dot(R1)

    # Scene
    scene = pyrender.Scene(
        ambient_light=[0.4, 0.4, 0.4], bg_color=[0.5, 0.5, 0.5, 0.0]
    )
    scene.add(key_light, pose=key_pose)
    scene.add(back_light, pose=back_pose)
    scene.add_node(camera_node)
    scene.add(mesh_pyrender)

    renderer = pyrender.OffscreenRenderer(camera_width, camera_height)
    try:
        rendered_img, _ = renderer.render(
            scene, flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.ALL_SOLID
        )
    finally:
        renderer.delete()
    del scene

    # Blending rendered image and original image.
    # ``pyrender`` returns RGBA, but ``cv2.imdecode`` / ``cv2.imwrite`` use BGR,
    # so swap channels on the rendered RGB before blending.
    rendered_img = cv2.cvtColor(rendered_img, cv2.COLOR_RGBA2BGRA)
    rendered_img = rendered_img.astype("float32") / 255.0
    rendered_img[:, :, 3] *= alpha
    original_img = original_img.astype("float32") / 255.0
    result_img = (
        rendered_img[:, :, :3] * rendered_img[:, :, 3][..., None]
        + original_img[:, :, :3] * (1 - rendered_img[:, :, 3][..., None])
    )
    result_img = (result_img * 255).astype("uint8")

    cv2.imwrite(str(out_path), result_img)
    print(f"Saved overlay to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npz_path",
        type=Path,
        default=DEFAULT_NPZ_PATH,
        help="Path to the input .npz file produced by convert_sx_to_npz.py.",
    )
    parser.add_argument(
        "--out_path",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Path to save the output overlay PNG.",
    )
    parser.add_argument(
        "--smplh_npz",
        type=Path,
        default=DEFAULT_SMPLH_NPZ,
        help="Path to the SMPL-H neutral model .npz file.",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=DEFAULT_FRAME_IDX,
        help="Index of the frame in the NPZ to render.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Mesh opacity in [0, 1] (used when --mode=mesh).",
    )
    parser.add_argument(
        "--mode",
        choices=("mesh", "vertices", "none"),
        default=DEFAULT_MODE,
        help=(
            "Render the SMPL-H mesh, project its vertices as dots, or "
            "write the raw frame with no overlay."
        ),
    )
    parser.add_argument(
        "--vertex_radius",
        type=int,
        default=DEFAULT_VERTEX_RADIUS,
        help="Pixel radius of vertex markers (used when --mode=vertices).",
    )
    args = parser.parse_args()

    vis_overlay_npz(
        npz_path=args.npz_path,
        out_path=args.out_path,
        smplh_npz=args.smplh_npz,
        frame_idx=args.frame_idx,
        alpha=args.alpha,
        mode=args.mode,
        vertex_radius=args.vertex_radius,
    )

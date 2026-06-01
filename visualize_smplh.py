"""Visualize the SMPLH fitting results on top of the input video."""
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
from tqdm import tqdm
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
            # ``--data`` accepts the already-URL-encoded body; ``-L`` follows
            # redirects; ``-b ""`` enables the in-memory cookie jar; ``--fail``
            # turns 4xx/5xx into a non-zero exit.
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

    # Fallback: pure-stdlib path. Keeps cookies across the redirect and sends
    # browser-ish headers so the server doesn't bounce us to the login page.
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

    # On bad credentials the MPI server returns HTTP 200 with an HTML login
    # page rather than the tarball, which then blows up inside tarfile with a
    # cryptic "not an lzma file". Sniff the xz magic to fail clearly instead.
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


SMPLH_MODEL_URL = "https://mano.is.tue.mpg.de/download.php"

ASSET_DIR = Path(__file__).parent.parent / "assets"
DEFAULT_VIDEO_PATH = ASSET_DIR / "test.mp4"
DEFAULT_NPZ_PATH = ASSET_DIR / "test.npz"
DEFAULT_SMPLH_NPZ = SMPLH_MODEL_PATH
DEFAULT_OUT_PATH = None
DEFAULT_ALPHA = 0.7
DEFAULT_MAX_FRAMES = None


def vis_fit_npz(
    video_path: Path,
    npz_path: Path,
    out_path: Optional[Path] = DEFAULT_OUT_PATH,
    smplh_npz: Path = DEFAULT_SMPLH_NPZ,
    alpha: float = DEFAULT_ALPHA,
    max_frames: Optional[int] = DEFAULT_MAX_FRAMES
):
    """Visualize the SMPLH fitting results on top of the input video.

    Args:
        video_path: Path to the input video file
        npz_path: Path to the input .npz file with SMPLH parameters
        out_path: Path to save the output video
        smplh_npz: Path to the model .npz file
        alpha: Alpha blending value between 0 and 1
        max_frames: Maximum number of frames to process

    Raises:
        FileNotFoundError: If the video file, npz file, or smplh model file is not found

    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    if out_path is None:
        out_dir = Path(__file__).parent / "out_vis"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{video_path.stem}_vis.mp4"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing output video to {out_path}")

    smplh_data = np.load(npz_path, allow_pickle=True)

    smplh = _get_smplh(smplh_npz)
    smplh.beta = smplh_data['beta']

    assert video_path.stem in smplh_data['camera_names'], \
        f'Video name {video_path.stem} not found in {npz_path}'
    cam_idx = list(smplh_data['camera_names']).index(video_path.stem)
    camera_to_world = smplh_data['camera_to_world'][cam_idx]
    camera_to_image = smplh_data['camera_to_image'][cam_idx]
    camera_width = int(smplh_data['camera_widths'][cam_idx])
    camera_height = int(smplh_data['camera_heights'][cam_idx])

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f'Failed to open video: {video_path}'
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == camera_width, \
        'Video width does not match the one in npz'
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == camera_height, \
        'Video height does not match the one in npz'

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        cap.get(cv2.CAP_PROP_FPS),
        (camera_width, camera_height)
    )
    renderer = pyrender.OffscreenRenderer(camera_width, camera_height)

    max_frames_int = min(max_frames, smplh_data['thetas'].shape[0]) \
        if max_frames is not None else smplh_data['thetas'].shape[0]

    for frame_idx in tqdm(
        range(max_frames_int),
        desc="Processing frames"
    ):
        ret, original_img = cap.read()
        if not ret:
            break

        smplh.translation = smplh_data['translations'][frame_idx]
        smplh.theta = smplh_data['thetas'][frame_idx]

        # Mesh
        mesh_pyrender = pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(smplh.vertices * 100.0, smplh.triangles, process=False), smooth=True)
        mesh_pyrender.primitives[0].material.roughnessFactor = 0.6
        mesh_pyrender.primitives[0].material.alphaMode = "BLEND"
        mesh_pyrender.primitives[0].material.baseColorFactor = [1.0, 0.0, 0.0, 1.0]

        # Camera
        camera_matrix = camera_to_world.dot(rotation_matrix(np.pi, [1, 0, 0]))
        camera_pr = pyrender.IntrinsicsCamera(
            cx=camera_to_image[0, 2],
            cy=camera_to_image[1, 2] ,
            fx=camera_to_image[0, 0] ,
            fy=camera_to_image[1, 1],
            zfar=5000.0,
            name='cam',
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
        scene = pyrender.Scene(ambient_light=[0.4, 0.4, 0.4], bg_color=[0.5, 0.5, 0.5, 0.0])
        scene.add(key_light, pose=key_pose)
        scene.add(back_light, pose=back_pose)
        scene.add_node(camera_node)
        scene.add(mesh_pyrender)
        rendered_img, _ = renderer.render(
            scene, flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.ALL_SOLID
        )
        del scene

        # Blending rendered image and original image
        rendered_img = rendered_img.astype("float32") / 255.0
        rendered_img[:, :, 3] *= alpha
        original_img = original_img.astype("float32") / 255.0
        result_img = rendered_img[:, :, :3] * rendered_img[:, :, 3][..., None] \
            + original_img[:, :, :3] * (1 - rendered_img[:, :, 3][..., None])
        result_img = (result_img * 255).astype("uint8")
        writer.write(result_img)

    writer.release()
    cap.release()
    print(f"Saved output video to {out_path}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--video_path',
        type=Path,
        help='Path to the input video file.',
        default=DEFAULT_VIDEO_PATH
    )

    parser.add_argument(
        '--npz_path',
        type=Path,
        default=DEFAULT_NPZ_PATH,
        help='Path to the input .npz file with SMPLH parameters.'
    )

    parser.add_argument(
        '--out_path',
        type=Path,
        default=DEFAULT_OUT_PATH,
        help='Path to save the output video.'
    )

    parser.add_argument(
        '--smplh_npz',
        type=Path,
        default=DEFAULT_SMPLH_NPZ,
        help='Path to the model .npz file.'
    )

    parser.add_argument(
        '--alpha',
        type=float,
        default=DEFAULT_ALPHA,
        help='Alpha blending value between 0 and 1.'
    )

    parser.add_argument(
        '--max_frames',
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help='Maximum number of frames to process.'
    )

    args = parser.parse_args()

    vis_fit_npz(
        args.video_path,
        args.npz_path,
        args.out_path,
        args.smplh_npz,
        args.alpha,
        args.max_frames
    )

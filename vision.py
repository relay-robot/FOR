"""
ArUco tags -> 3D poses -> bird's-eye map.

The camera may look at the scene from any angle. Each tag's 3D pose comes from its 4 corners (solvePnP), so tags
at different heights (LeKiwi top plate, cart, table) are placed correctly. Everything is then expressed in a flat
map seen from straight above: x right, y down, in map pixels (MAP_PPM pixels per metre).
Angles are map angles in degrees: 0 = right, 90 = down (clockwise on screen).
"""
import math

import cv2
import numpy as np

from config import CART_ID, DEFAULT_TAG_M, LEKIWI_ID, MAP_PPM, MAP_PX, TAG_SIZE_M

_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_params = cv2.aruco.DetectorParameters()
_params.adaptiveThreshWinSizeMin = 3
_params.adaptiveThreshWinSizeMax = 53
_params.adaptiveThreshWinSizeStep = 4
_params.minMarkerPerimeterRate = 0.01
_params.polygonalApproxAccuracyRate = 0.05
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_detector = cv2.aruco.ArucoDetector(_dict, _params)

# tag corners in the tag's own frame (x right, y up, z out of the paper), order = OpenCV's: TL, TR, BR, BL
SQUARE = np.array([[-.5, .5, 0], [.5, .5, 0], [.5, -.5, 0], [-.5, -.5, 0]], np.float32)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def unit(angle_deg):
    r = math.radians(angle_deg)
    return np.array([math.cos(r), math.sin(r)])


def rot(v, angle_deg):
    r = math.radians(angle_deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


_ERODE = np.ones((3, 3), np.uint8)


def detect(frame):
    """[(id, 4x2 corner pixels)] on the full frame.
    A thin bright wire lying across a tag's black border breaks the outline and the tag is missed. A second pass
    on a slightly darkened (eroded) image removes such thin bright lines; its corners sit about 1 pixel outwards,
    so it is used only for tags the normal pass did not find."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = {}
    for image in (gray, cv2.erode(gray, _ERODE)):
        corners, ids, _ = _detector.detectMarkers(image)
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                found.setdefault(int(i), c[0])
    return list(found.items())


def camera_matrix(width, height, f, ref_width):
    f = f * width / ref_width
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], float)


class TopDown:
    def __init__(self, K, k1=0.0):
        self.K, self.dist = K, np.array([k1, 0, 0, 0, 0], float)
        self.R0 = self.t0 = None             # map frame in the camera frame (set from the cart tag)
        self._ref = []

    def _pose(self, tag_id, quad):
        """Tag pose in the camera frame. A flat square always has two possible poses, tilted opposite ways.
        Take the one that lies flat on the map plane. Before the map exists: the one facing up in the picture,
        which is right for an upright camera that looks down at the table."""
        size = TAG_SIZE_M.get(tag_id, DEFAULT_TAG_M)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(SQUARE * size, quad.astype(np.float32), self.K, self.dist,
                                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols = [(cv2.Rodrigues(r)[0], t.ravel(), float(e[0])) for r, t, e in zip(rvecs, tvecs, errs)]
        if len(sols) > 1:
            if self.R0 is not None:
                sols.sort(key=lambda s: -float(s[0][:, 2] @ self.R0[:, 2]))     # the one parallel to the map plane
            else:
                sols.sort(key=lambda s: float(s[0][1, 2]))    # the one whose top face points up in the picture
        return sols[0][0], sols[0][1], size

    def _try_reference(self, found):
        """Map frame, from the first 10 frames that show both tags:
        - "up" comes from the LeKiwi tag, because the LeKiwi's top plate is level. (The cart tag is NOT level: its
          card slopes down from the cart to the table, so it must not define the map plane.)
        - the origin and the x direction come from the cart tag."""
        found = dict(found)
        if CART_ID not in found or LEKIWI_ID not in found:
            return
        self._ref.append((self._pose(CART_ID, found[CART_ID]), self._pose(LEKIWI_ID, found[LEKIWI_ID])))
        if len(self._ref) < 10:
            return
        z = np.mean([lek[0][:, 2] for _, lek in self._ref], axis=0)
        z /= np.linalg.norm(z)
        x = self._ref[-1][0][0][:, 0]
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        self.R0 = np.stack([x, np.cross(z, x), z], axis=1)
        self.t0 = np.mean([cart[1] for cart, _ in self._ref], axis=0)

    @property
    def ready(self):
        return self.R0 is not None

    @property
    def camera_xy(self):
        """Where the camera is, straight down onto the map (map pixels)."""
        return self.to_map(-self.R0.T @ self.t0)

    def image_to_map(self, pixels, z):
        """Picture pixels of points lying at height z (metres, map frame) -> map pixels."""
        cam = -self.R0.T @ self.t0
        out = []
        for u, vv in np.asarray(pixels, float):
            ray = self.R0.T @ np.linalg.solve(self.K, np.array([u, vv, 1.0]))
            s = (z - cam[2]) / ray[2]
            out.append(self.to_map(cam + s * ray))
        return np.array(out)

    def to_map(self, p_world):
        """Map-frame metres (x, y) -> map pixels."""
        return np.array([MAP_PX / 2 + MAP_PPM * p_world[0], MAP_PX / 2 - MAP_PPM * p_world[1]])

    def update(self, frame):
        """{id: dict(xy, angle, side, quad, z)} in map pixels / map degrees. Empty until both the cart tag and the
        LeKiwi tag have been seen together."""
        found = detect(frame)
        if not self.ready:
            self._try_reference(found)
            if not self.ready:
                return {}
        return {tag_id: self.tag_from_quad(tag_id, quad) for tag_id, quad in found}

    def tag_from_quad(self, tag_id, quad):
        """Map pose of one tag from its 4 picture corners (live, or remembered while the camera has not moved)."""
        R, t, size = self._pose(tag_id, quad)
        Rw, pw = self.R0.T @ R, self.R0.T @ (t - self.t0)
        corners = np.array([self.to_map(pw + Rw @ (c * size)) for c in SQUARE])
        up = Rw[:, 1]                                             # the tag's "up" edge direction in the map frame
        return dict(xy=self.to_map(pw), angle=math.degrees(math.atan2(-up[1], up[0])),
                    side=size * MAP_PPM, quad=corners, z=float(pw[2]))

    def view(self, frame):
        """The camera image warped to the map (things above the table plane look stretched; tags are drawn exact)."""
        if not self.ready:
            return np.zeros((MAP_PX, MAP_PX, 3), np.uint8)
        G = self.K @ np.column_stack([self.R0[:, 0], self.R0[:, 1], self.t0])          # map metres -> image
        A = np.array([[MAP_PPM, 0, MAP_PX / 2], [0, -MAP_PPM, MAP_PX / 2], [0, 0, 1]])  # map metres -> map pixels
        return cv2.warpPerspective(frame, A @ np.linalg.inv(G), (MAP_PX, MAP_PX))


def find_table(frame):
    """Outline of the table top in the picture: Nx2 pixels (a convex polygon), or None.
    The table is the large plain grey area around the middle of the picture. Its edge strip is wood-coloured:
    that strip is used as a cut line, because a grey chair standing against the table would otherwise count as
    table. Parts of the table outside the picture are not included, so the edge of the picture is an edge too."""
    h, w = frame.shape[:2]
    k = max(1, w // 960)
    small = cv2.resize(frame, (w // k, h // k), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    sh, sw = lab.shape[:2]
    mid = lab[sh // 3:2 * sh // 3, sw // 3:2 * sw // 3].reshape(-1, 3)
    grey = mid[(np.abs(mid[:, 1] - 128) < 8) & (np.abs(mid[:, 2] - 128) < 8) & (mid[:, 0] > 110) & (mid[:, 0] < 225)]
    if len(grey) < 0.15 * len(mid):
        return None
    ref = np.median(grey, axis=0)
    d = np.abs(lab - ref)
    mask = ((d[..., 0] < 55) & (d[..., 1] < 8) & (d[..., 2] < 8)).astype(np.uint8)
    wood = ((lab[..., 1] - 128 > 4) & (lab[..., 2] - 128 > 12)).astype(np.uint8)          # reddish-yellow strip
    mask[cv2.dilate(wood, np.ones((5, 5), np.uint8)) > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    centre = labels[sh // 3:2 * sh // 3, sw // 3:2 * sw // 3]
    counts = np.bincount(centre[centre > 0], minlength=n)
    if counts.max() == 0:
        return None
    best = int(np.argmax(counts))
    if stats[best, cv2.CC_STAT_AREA] < 0.08 * mask.size:
        return None
    contours, _ = cv2.findContours((labels == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    poly = cv2.approxPolyDP(hull, 0.005 * cv2.arcLength(hull, True), True)
    return poly[:, 0].astype(float) * k


def calibrate_focal(views, width, height):
    """views: list of 4x2 corner arrays of any tags at many tilts. Returns (focal px, k1, rms px)."""
    obj = [SQUARE.copy() for _ in views]
    img = [v.astype(np.float32) for v in views]
    K0 = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, (width, height), K0, None, flags=flags)
    return float(K[0, 0]), float(dist.ravel()[0]), float(rms)

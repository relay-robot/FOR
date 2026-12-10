"""Grid map + A* + path straightening. A* and simplify follow path_planning_robot/planner.py."""
import heapq
import math

import cv2
import numpy as np

from config import CELL, OBSTACLE_IDS, OBSTACLE_SCALE


def to_cell(xy):
    return (int(xy[1]) // CELL, int(xy[0]) // CELL)


def to_pixel(rc):
    return (rc[1] * CELL + CELL // 2, rc[0] * CELL + CELL // 2)


def build_grid(shape, tags, cart_xy, cart_radius_px):
    """1 = obstacle. Obstacle tags, a disc around the cart, and the image border."""
    mask = np.zeros(shape[:2], np.uint8)
    for mid in OBSTACLE_IDS:
        if mid in tags:
            q = tags[mid]["quad"]
            c = q.mean(axis=0)
            cv2.fillConvexPoly(mask, ((q - c) * OBSTACLE_SCALE + c).astype(np.int32), 255)
    if cart_xy is not None:
        cv2.circle(mask, (int(cart_xy[0]), int(cart_xy[1])), int(cart_radius_px), 255, -1)
    rows, cols = shape[0] // CELL, shape[1] // CELL
    blocks = mask[:rows * CELL, :cols * CELL].reshape(rows, CELL, cols, CELL).max(axis=(1, 3))
    grid = (blocks > 0).astype(np.uint8)
    grid[0, :] = grid[-1, :] = 1
    grid[:, 0] = grid[:, -1] = 1
    return grid


def inflate(grid, cells):
    return cv2.dilate(grid, np.ones((2 * cells + 1, 2 * cells + 1), np.uint8))


def make_cost(inflated, safe_cells=4, weight=3):
    dist = cv2.distanceTransform((inflated == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(safe_cells - dist, 0, None) * weight


def astar(grid, start, goal, cost):
    rows, cols = grid.shape
    h = lambda a: abs(a[0] - goal[0]) + abs(a[1] - goal[1])
    open_list = [(h(start), 0, start)]
    g, parent, closed = {start: 0}, {}, set()
    while open_list:
        _, g_cur, cur = heapq.heappop(open_list)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        closed.add(cur)
        r, c = cur
        for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= n[0] < rows and 0 <= n[1] < cols) or grid[n] or n in closed:
                continue
            new_g = g_cur + 1 + cost[n]
            if new_g < g.get(n, float("inf")):
                g[n], parent[n] = new_g, cur
                heapq.heappush(open_list, (new_g + h(n), new_g, n))
    return None


def _line_ok(grid, cost, a, b, limit):
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2 + 1
    rs = np.rint(np.linspace(a[0], b[0], n)).astype(int)
    cs = np.rint(np.linspace(a[1], b[1], n)).astype(int)
    return not grid[rs, cs].any() and cost[rs, cs].max() <= limit + 1e-6


def simplify(path, grid, cost):
    pts, i = [path[0]], 0
    costs = [cost[p] for p in path]
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _line_ok(grid, cost, path[i], path[j], max(costs[i:j + 1])):
            j -= 1
        pts.append(path[j])
        i = j
    return pts


def seg_dist(xy, a, b):
    """Distance from point xy to the segment a-b."""
    a, b, xy = np.array(a, float), np.array(b, float), np.array(xy, float)
    v = b - a
    L2 = float(v @ v)
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((xy - a) @ v) / L2))
    return float(np.linalg.norm(a + t * v - xy))


def plan(shape, tags, start_xy, goal_xy, cart_xy, cart_radius_px, inflate_cells, corridor_px, around_px, table=None,
         table_cells=4):
    """Returns (waypoints in pixels, grid, inflated, status). Waypoints run from start_xy to goal_xy.
    With `table` (polygon in pixels): only cells on the table are open, and the robot centre keeps table_cells
    away from its edge. Without it, the allowed area (keeps the robot on the table) is: within corridor_px of the straight line start -> goal, or
    within (cart -> goal distance + around_px) of the cart, so that it can go round the cart."""
    grid = build_grid(shape, tags, cart_xy, cart_radius_px)
    inflated = inflate(grid, inflate_cells)
    if table is not None:                        # everything that is not table top is a wall
        on_table = np.zeros((grid.shape[0] * CELL, grid.shape[1] * CELL), np.uint8)
        cv2.fillPoly(on_table, [np.asarray(table, np.int32)], 1)
        off = (on_table.reshape(grid.shape[0], CELL, grid.shape[1], CELL).min(axis=(1, 3)) == 0).astype(np.uint8)
        grid = np.maximum(grid, off)
        # the edge needs a smaller margin than an obstacle: only the wheels must stay on the table
        inflated = np.maximum(inflated, inflate(off, table_cells))
    rows, cols = grid.shape
    start, goal = to_cell(start_xy), to_cell(goal_xy)
    for p in (start, goal):
        if not (0 <= p[0] < rows and 0 <= p[1] < cols):
            return None, grid, inflated, "start or goal outside the image"
    free = inflated.copy()
    for p in (start, goal):                      # start/goal inside the safety margin (not a real obstacle): open it
        if free[p] and not grid[p]:
            k = inflate_cells + 1
            rs, cs = slice(max(0, p[0] - k), p[0] + k + 1), slice(max(0, p[1] - k), p[1] + k + 1)
            free[rs, cs][grid[rs, cs] == 0] = 0
    if free[start] or free[goal]:
        return None, grid, inflated, "start or goal inside an obstacle"
    rr, cc = np.mgrid[0:rows, 0:cols]
    px = np.stack([cc * CELL + CELL / 2, rr * CELL + CELL / 2], axis=-1).astype(float)
    a, b = np.array(start_xy, float), np.array(goal_xy, float)
    v = b - a
    t = np.clip(((px - a) @ v) / max(float(v @ v), 1e-9), 0, 1)
    outside = np.linalg.norm(a + t[..., None] * v - px, axis=-1) > corridor_px if table is None else np.zeros((rows, cols), bool)
    if cart_xy is not None:                      # going round the cart is allowed too
        ring = max(np.linalg.norm(np.array(goal_xy, float) - cart_xy),
                   cart_radius_px + inflate_cells * CELL) + around_px      # room to pass the cart's keep-out zone
        outside &= np.linalg.norm(px - np.array(cart_xy, float), axis=-1) > ring
    free[outside] = 1
    inflated = np.maximum(inflated, outside.astype(np.uint8))
    free[start] = free[goal] = 0
    cost = make_cost(inflated)
    path = astar(free, start, goal, cost)
    if not path:
        return None, grid, inflated, "no path"
    wps = [to_pixel(p) for p in simplify(path, free, cost)]
    wps[0], wps[-1] = tuple(start_xy), tuple(goal_xy)      # exact ends, not cell centres
    return wps, grid, inflated, "ok"


def lookahead(wps, xy, dist_px):
    """Point on the polyline dist_px ahead of the closest point to xy, and the path length left."""
    best = (float("inf"), 0, 0.0)
    for i in range(len(wps) - 1):
        a, b = np.array(wps[i], float), np.array(wps[i + 1], float)
        v = b - a
        L2 = float(v @ v)
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((np.array(xy) - a) @ v) / L2))
        d = float(np.linalg.norm(a + t * v - xy))
        if d < best[0]:
            best = (d, i, t)
    _, i, t = best
    seg = [math.dist(wps[k], wps[k + 1]) for k in range(len(wps) - 1)]
    remaining = seg[i] * (1 - t) + sum(seg[i + 1:])
    need, k, tk = dist_px, i, t
    while k < len(seg):
        left = seg[k] * (1 - tk)
        if need <= left and seg[k] > 0:
            tk += need / seg[k]
            a, b = np.array(wps[k], float), np.array(wps[k + 1], float)
            return a + tk * (b - a), remaining
        need -= left
        k, tk = k + 1, 0.0
    return np.array(wps[-1], float), remaining

"""FR3 + Franka Hand kinematics from MuJoCo Menagerie's fr3.xml / panda.xml (body offsets copied from there)."""
import numpy as np


def quat(w, x, y, z):
    q = np.array([w, x, y, z], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T(R=np.eye(3), p=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# (pos, quat) of link1..link7 relative to the parent, each followed by a z joint
LINKS = [((0, 0, 0.333), (1, 0, 0, 0)),
         ((0, 0, 0), (1, -1, 0, 0)),
         ((0, -0.316, 0), (1, 1, 0, 0)),
         ((0.0825, 0, 0), (1, 1, 0, 0)),
         ((-0.0825, 0.384, 0), (1, -1, 0, 0)),
         ((0, 0, 0), (1, 1, 0, 0)),
         ((0.088, 0, 0), (1, 1, 0, 0))]
LIMITS = np.array([[-2.9007, 2.9007], [-1.8361, 1.8361], [-2.9007, 2.9007], [-3.0770, -0.1169],
                   [-2.8763, 2.8763], [0.4398, 4.6216], [-3.0508, 3.0508]])
HAND = T(quat(0.9238795, 0, 0, -0.3826834), (0, 0, 0.107))
TCP = T(p=(0, 0, 0.1034))


def fk(base, q):
    """World transforms of link0..link7 and the hand."""
    out = [base]
    M = base
    for (p, qq), a in zip(LINKS, q):
        M = M @ T(quat(*qq), p) @ T(rotz(a))
        out.append(M)
    out.append(M @ HAND)
    return out


def tcp(base, q):
    return fk(base, q)[-1] @ TCP


def rotvec(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a))
    return a * v


def ik(base, target, q0, iters=600, rest=None, w_rest=0.02):
    """Damped least squares to a 4x4 target of the TCP, within joint limits, pulled towards `rest`."""
    q = np.array(q0, float)
    rest = q.copy() if rest is None else np.asarray(rest, float)
    for _ in range(iters):
        M = tcp(base, q)
        e = np.concatenate([target[:3, 3] - M[:3, 3], rotvec(target[:3, :3] @ M[:3, :3].T)])
        J = np.zeros((6, 7))
        for i in range(7):
            dq = q.copy()
            dq[i] += 1e-5
            Mi = tcp(base, dq)
            J[:3, i] = (Mi[:3, 3] - M[:3, 3]) / 1e-5
            J[3:, i] = rotvec(Mi[:3, :3] @ M[:3, :3].T) / 1e-5
        lam = 0.05
        step = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        N = np.eye(7) - np.linalg.pinv(J) @ J
        q = np.clip(q + step + N @ (w_rest * (rest - q)), LIMITS[:, 0] + 0.05, LIMITS[:, 1] - 0.05)
    M = tcp(base, q)
    err = np.linalg.norm(target[:3, 3] - M[:3, 3]), np.linalg.norm(rotvec(target[:3, :3] @ M[:3, :3].T))
    return q, err

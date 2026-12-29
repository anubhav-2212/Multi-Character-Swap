"""Choose an exclusive mapping from detected faces to reference identities."""

from functools import lru_cache


def assign_faces(distances, threshold):
    """Minimize total distance, allowing each identity to remain unmatched."""
    identity_count = len(distances[0]) if len(distances) else 0

    @lru_cache(maxsize=None)
    def solve(face_index, used):
        if face_index == len(distances):
            return 0.0, ()
        best_cost, best_pairs = solve(face_index + 1, used)
        for identity_index, distance in enumerate(distances[face_index]):
            bit = 1 << identity_index
            if used & bit or distance >= threshold:
                continue
            later_cost, later_pairs = solve(face_index + 1, used | bit)
            cost = float(distance) - threshold + later_cost
            if cost < best_cost:
                best_cost = cost
                best_pairs = ((face_index, identity_index), *later_pairs)
        return best_cost, best_pairs

    return solve(0, 0)[1]

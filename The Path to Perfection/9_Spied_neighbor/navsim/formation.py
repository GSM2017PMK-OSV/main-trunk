def formation_offsets(name: str, n: int, spacing: float) -> np.ndarray:
    if name == "line":
        return formation_line(n, spacing)
    if name == "circle":
        return formation_circle(n, spacing)
    if name == "v":
        return formation_v(n, spacing)
    raise ValueError(f"Unknown formation: {name}")

from scripts.helipad_govmap import zone_hits


def grid(n, painted):
    return [[1 if (r, c) in painted else 0 for c in range(n)] for r in range(n)]


def test_point_inside_a_painted_zone_hits_every_tolerance():
    n = 101                                  # 101 px over 2 x 1000 m -> ~19.8 m/px, centre at (50, 50)
    g = grid(n, {(50, 50), (50, 51)})
    assert zone_hits(g, half_m=1000) == {"5": True, "500": True, "1000": True}


def test_distance_to_the_nearest_painted_pixel_sets_the_tolerances():
    n = 101
    m_per_px = 2000 / n
    near = round(400 / m_per_px)             # ~400 m east of touchdown
    assert zone_hits(grid(n, {(50, 50 + near)}), half_m=1000) == {"5": False, "500": True, "1000": True}
    far = round(800 / m_per_px)
    assert zone_hits(grid(n, {(50 - far, 50)}), half_m=1000) == {"5": False, "500": False, "1000": True}
    assert zone_hits(grid(n, set()), half_m=1000) == {"5": False, "500": False, "1000": False}


def test_corner_paint_outside_one_km_circle_does_not_count():
    n = 101
    assert zone_hits(grid(n, {(0, 0)}), half_m=1000)["1000"] is False   # corner is ~1414 m away


def hatched(n, inside):
    """Diagonal hatch lines every 14 px over the cells where inside(r, c) holds (how GovMap draws firing zones)."""
    return [[1 if inside(r, c) and (r + c) % 14 == 0 else 0 for c in range(n)] for r in range(n)]


N, HALF = 441, 1100                           # the real render: 441 px over 2.2 km = 5 m/px, hatch lines ~70 m apart
C = 220


def test_a_point_between_hatch_lines_inside_a_hatched_zone_is_inside():
    g = hatched(N, lambda r, c: True)         # (220 + 220) % 14 != 0: no paint at the point itself
    assert g[C][C] == 0 and zone_hits(g, half_m=HALF)["5"] is True


def test_a_point_just_outside_a_hatched_zone_is_not_inside_but_near():
    g = hatched(N, lambda r, c: c > C + 24)    # zone starts ~120 m east
    hits = zone_hits(g, half_m=HALF)
    assert hits["5"] is False and hits["500"] is True

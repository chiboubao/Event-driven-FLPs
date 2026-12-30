"""
Geometry of the workshop: sites on a square grid of aisles, and the symmetries of this grid.

A workstation has a configuration: (site, reference corner, shape). The configuration gives the position
of its pickup point P and of its delivery point D on the aisles around the site.

A rotation of the grid by 0, 90, 180 or 270 degrees, or one of its four mirrors, keeps every distance.
A layout and its (up to) 8 images therefore have the same cost: they are the same solution.
"""

SHAPES = ('U_shape', 'U_shape_prime', 'L_shape', 'L_shape_prime', 'I_shape')


def point_key(point):
    """Exact integer key of a position (coordinates are multiples of 0.5)."""
    return int(round(point[0] * 2)), int(round(point[1] * 2))


def _toward(p, q, distance):
    """Point at this distance from p in the direction of q (horizontal or vertical segment)."""
    dx = 0 if q[0] == p[0] else (1 if q[0] > p[0] else -1)
    dy = 0 if q[1] == p[1] else (1 if q[1] > p[1] else -1)
    return p[0] + dx * distance, p[1] + dy * distance


def _middle(p, q):
    return (p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5


class Workshop:
    def __init__(self, sites, positions):
        """
        sites:      for each site, its 4 corners in cyclic order, starting with the default reference corner
        positions:  {corner: (x, y)}
        """
        self.corners = [list(c) for c in sites]
        self.position = {c: (float(x), float(y)) for c, (x, y) in positions.items()}
        self.corner_at = {point_key(p): c for c, p in self.position.items()}
        xs, ys = [p[0] for p in self.position.values()], [p[1] for p in self.position.values()]
        self.xmin, self.xmax, self.ymin, self.ymax = min(xs), max(xs), min(ys), max(ys)
        self.site_of_corners = {frozenset(c): i for i, c in enumerate(self.corners)}
        self.symmetries = self._symmetries()

        # (site, P, D) -> (reference corner, shape)
        self.configuration_at = {}
        for site, corners in enumerate(self.corners):
            for reference in corners:
                for shape in SHAPES:
                    p, d = self.pickup_delivery(site, reference, shape)
                    self.configuration_at[(site, point_key(p), point_key(d))] = (reference, shape)

    def pickup_delivery(self, site, reference, shape):
        """Positions of P and D for a configuration."""
        corners = self.corners[site]
        i = corners.index(reference)
        a, b, c, d = [self.position[k] for k in corners[i:] + corners[:i]]
        if shape == 'U_shape':
            return _toward(a, b, 1), _toward(a, b, 2)
        if shape == 'U_shape_prime':
            return _toward(a, b, 2), _toward(a, b, 1)
        if shape == 'L_shape':
            return _middle(a, b), _middle(b, c)
        if shape == 'L_shape_prime':
            return _middle(b, c), _middle(a, b)
        if shape == 'I_shape':
            return _middle(a, b), _middle(c, d)
        raise ValueError(f'unknown shape {shape}')

    def _symmetries(self):
        """The rotations and mirrors that map the grid, and every site, onto itself. The first is the identity."""
        cx, cy = (self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2
        maps = [lambda u, v: (u, v), lambda u, v: (-v, u), lambda u, v: (-u, -v), lambda u, v: (v, -u),      # rotations
                lambda u, v: (-u, v), lambda u, v: (u, -v), lambda u, v: (v, u), lambda u, v: (-v, -u)]      # mirrors

        def around_centre(f):
            def g(p):
                u, v = f(p[0] - cx, p[1] - cy)
                return u + cx, v + cy
            return g

        def maps_every_site(g):
            for corners in self.corners:
                image = [self.corner_at.get(point_key(g(self.position[c]))) for c in corners]
                if None in image or frozenset(image) not in self.site_of_corners:
                    return False
            return True

        return [g for g in map(around_centre, maps) if maps_every_site(g)]

    def image(self, g, configuration):
        """The configuration obtained by applying the symmetry g."""
        site, reference, shape = configuration
        p, d = self.pickup_delivery(site, reference, shape)
        corners = frozenset(self.corner_at[point_key(g(self.position[c]))] for c in self.corners[site])
        new_site = self.site_of_corners[corners]
        return (new_site, *self.configuration_at[(new_site, point_key(g(p)), point_key(g(d)))])

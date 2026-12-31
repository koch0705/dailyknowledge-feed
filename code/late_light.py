"""What a runner sees when light is slow: a street of posts, drawn from above.

You start at one end of a street and run along it. Light travels at 1 unit per second here.
Everything you see left its post some time ago, and running changes the angle it arrives at.
Plain Python, nothing to install.
"""
import math


def seen(x, y, v):
    """A post stands at (x, y) in the street's own frame. You are at (0, 0), running along x at speed v.
    Returns where the post appears to be, in your frame, and its colour shift."""
    t = -math.hypot(x, y)                           # its light left this long ago (light speed is 1)
    g = 1 / math.sqrt(1 - v * v)
    seen_x = g * (x - v * t)                        # the Lorentz transform of the event "light left the post"
    dist = math.hypot(seen_x, y)
    return seen_x, y, dist / math.hypot(x, y)       # last number: how many times faster the light waves arrive


def angle(x, y):
    return math.degrees(math.atan2(y, x))


def picture(points, width=61, x_range=(-15, 15)):
    """Mark points on a strip seen from above. You are the @ at the bottom."""
    rows = [[" "] * width for _ in range(2)]
    place = lambda x: round((x - x_range[0]) / (x_range[1] - x_range[0]) * (width - 1))
    for x, name in points:
        if x_range[0] <= x <= x_range[1]:
            rows[0][place(x)] = name
    rows[1][place(0)] = "@"
    return "\n".join("".join(r).rstrip() for r in rows)


if __name__ == "__main__":
    posts = list(zip(range(-6, 7, 2), "abcdefg"))   # seven posts, 2 apart, on a wall 2 to your left
    for v in (0.0, 0.5, 0.8, 0.95):
        print(f"\nrunning at {v} of light speed")
        print(picture([(seen(x, 2, v)[0], name) for x, name in posts]))
        for x, name in posts:
            sx, sy, shift = seen(x, 2, v)
            print(f"  post {name}: really at x = {x:+d}, seen at x = {sx:+6.2f}, angle {angle(x, 2):5.1f} -> "
                  f"{angle(sx, sy):5.1f} degrees, light waves x {shift:.2f}")
    print("\na post 10 ahead, just as you start to run (sideways distance 0):")
    for v in (0.0, 0.2, 0.5, 0.8, 0.95):
        print(f"  speed {v}: it looks {seen(10, 0, v)[0]:.2f} away")
    print("\nyour clock against the street's clock over a run of 100 units:")
    for v in (0.2, 0.5, 0.8, 0.95):
        print(f"  speed {v}: street says {100 / v:.1f} s, you say {100 / v * math.sqrt(1 - v * v):.1f} s")

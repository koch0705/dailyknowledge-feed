"""Where are you, with a bowl of mercury, a thermometer and your own feet? Needs numpy."""
import math
import numpy as np


def latitude(double_angle, sun_declination):
    """Noon, sun to the south. The angle between the sun and its reflection is twice its height."""
    return 90 - double_angle / 2 + sun_declination


def pressure(metres):
    return 1013.25 * (1 - 2.25577e-5 * metres) ** 5.25588          # standard atmosphere, hPa


def boiling_point(hpa):
    """Magnus formula turned round: the temperature at which steam pressure equals air pressure."""
    x = math.log(hpa / 6.1094)
    return 243.04 * x / (17.625 - x)


def boiling_point_at(metres):
    return boiling_point(pressure(metres)) - boiling_point(1013.25) + 100   # pinned to 100 C at sea level


def height_from(temp):
    low, high = 0.0, 9000.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if boiling_point_at(mid) > temp else (low, mid)
    return low


if __name__ == "__main__":
    print("latitude from a double angle of 78.40 and the sun at -21.15:", round(latitude(78.40, -21.15), 3))
    print("one minute of arc on the ground:", round(6371 * math.pi / 180 / 60, 3), "km")
    for ft in (0, 4000, 11700, 12000, 15000):
        m = ft * 0.3048
        print(f"{ft:>6} ft = {m:6.0f} m: pressure {pressure(m):7.1f} hPa, water boils at {boiling_point_at(m):.2f} C")
    t = boiling_point_at(11700 * 0.3048)
    for err in (-0.5, -0.1, 0.1, 0.5):
        print(f"  thermometer off by {err:+.1f} C: height reads {height_from(t + err) / 0.3048:7.0f} ft")
    N = 2_500_000
    rng = np.random.default_rng(0)
    print("\nWalk of 2,500,000 paces of 31 inches. End error in miles, 5 walkers each:")
    for wobble, bias in ((3, 0), (0, 0.3), (3, 0.3)):
        ends = [(rng.normal(31 + bias, wobble, N).sum() - 31 * N) / 63360 for _ in range(5)]
        print(f"  wobble {wobble} in, bias {bias} in:", " ".join(f"{e:+.2f}" for e in ends))
    print("  theory for wobble alone:", round(3 * math.sqrt(N) / 63360, 3), "miles; whole walk:", round(31 * N / 63360), "miles")
    print("\nMiscounting one bead (100 paces) every 50 beads, by chance too many or too few:")
    ends = [rng.choice([-1, 1], N // 5000).sum() * 100 * 31 / 63360 for _ in range(5)]
    print("  ", " ".join(f"{e:+.2f}" for e in ends), "miles")

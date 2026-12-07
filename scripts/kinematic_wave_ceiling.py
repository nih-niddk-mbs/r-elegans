"""Ceiling on propulsion from a perfect prescribed travelling wave in the project's body models (E207).

Uses the kinematic `simulate_traveling_wave` (linear RFT drag, no neural control): joint angle
amplitude A rad, 1.8 Hz, four cycles. Positive `waves_along_body` = phase k*s - f*t with joint index s
(tail = 0, head = 10), i.e. a wave toward the head (backward swimming); negative = head-to-tail wave
(forward swimming). Reports displacement along the body axis per cycle in body lengths.
Run: JAX_PLATFORMS=cpu python scripts/kinematic_wave_ceiling.py
"""
from r_elegans.body.calibration import physical_muscle_body_params
from r_elegans.body.mechanics import simulate_traveling_wave

FREQ, DT, CYCLES = 1.8, 0.005, 4


def displacement_per_cycle(params, amplitude, waves):
    steps = int(CYCLES / FREQ / DT)
    _, traj = simulate_traveling_wave(params, steps=steps, dt=DT, amplitude=amplitude, frequency=FREQ,
                                      waves_along_body=waves)
    length = float(params.segment_length) * 12
    delta = traj.position[-1] - traj.position[0]
    return float(delta[0]) / length / CYCLES, float(delta[1]) / length / CYCLES


def main():
    for medium in ('liquid', 'agar'):
        params = physical_muscle_body_params(12, medium=medium).mechanics
        print('medium %s: perpendicular/parallel drag %.2f' % (
            medium, float(params.perpendicular_drag / params.parallel_drag)))
        for waves in (-1.0, -1.5, 1.0):
            for amplitude in (0.04, 0.07, 0.15, 0.25, 0.35):
                dx, dy = displacement_per_cycle(params, amplitude, waves)
                print('  waves %+.1f amplitude %.2f rad: axial %+.5f BL/cycle, lateral %+.5f BL/cycle' % (
                    waves, amplitude, dx, dy))


if __name__ == '__main__':
    main()

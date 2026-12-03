"""Time public SDK reads from seeded cultures at the project's three pilot sizes."""

import csv
import os
import sys
from time import perf_counter

import cl
from cl.sim import clear_simulator_data_source, set_simulator_data_source


def measure_sdk_read(neuron_count: int) -> tuple[float, float, int]:
    """Time startup and a 250 ms observation after a 40 ms warm-up.

    @param neuron_count: Number of simulated neurons using the source's default seeds.
    @type neuron_count: int
    @return: Session startup seconds, warm read seconds and electrode detection count.
    @rtype: tuple[float, float, int]
    """
    set_simulator_data_source("cl1_sim.bridge.source:CultureDataSource", config={"neuron_count": neuron_count})
    try:
        start_wall: float = perf_counter()
        with cl.open() as device:
            start_frame: int = device.timestamp()
            startup_seconds: float = perf_counter() - start_wall
            warmup = device.read(1000, start_frame, analysis=True)
            start_wall = perf_counter()
            observation = device.read(6250, warmup.stop_timestamp, analysis=True)
            return startup_seconds, perf_counter() - start_wall, len(observation.spikes)
    finally:
        clear_simulator_data_source()


if __name__ == "__main__":
    os.environ["CL_SDK_ACCELERATED_TIME"] = "1"  # Producer progresses when the client requests frames.
    os.environ["CL_SDK_VISUALISATION"] = "0"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["neurons", "startup_wall_s", "read_simulated_s", "read_wall_s", "electrode_spikes"])
    for size in (100, 500, 1000):
        startup, read, count = measure_sdk_read(size)
        writer.writerow([size, f"{startup:.3f}", "0.250", f"{read:.3f}", count])

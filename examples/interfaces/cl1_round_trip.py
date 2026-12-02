"""Send a pulse through the CL1 SDK simulator and verify a synthetic echo spike."""

import cl
from cl.sim import clear_simulator_data_source, set_simulator_data_source

from examples.interfaces.echo_source import ECHO_DELAY_FRAMES, EchoSource


def verify_cl1_round_trip() -> None:
    """Check that the public client receives one spike at the expected frame."""
    set_simulator_data_source(EchoSource)
    try:
        with cl.open() as neurons:
            start_frame: int = neurons.timestamp()
            neurons.stim(8, cl.StimDesign(160, -1.0, 160, 1.0))
            response = neurons.read(25_000, start_frame, analysis=True)
            assert len(response.stims) == 1 and len(response.spikes) == 1
            pulse, spike = response.stims[0], response.spikes[0]
            assert pulse.channel == spike.channel == 8
            assert spike.timestamp == pulse.timestamp + ECHO_DELAY_FRAMES
            # Adjacent windows share an endpoint. Only the second contains the echo.
            before_echo = neurons.read(ECHO_DELAY_FRAMES, pulse.timestamp, analysis=True)
            at_echo = neurons.read(1, spike.timestamp, analysis=True)
            assert not before_echo.spikes
            assert [(s.timestamp, s.channel) for s in at_echo.spikes] == [(spike.timestamp, 8)]
            print(f"Channel {spike.channel}: pulse frame {pulse.timestamp}, spike frame {spike.timestamp}")
    finally:
        clear_simulator_data_source()


if __name__ == "__main__":
    verify_cl1_round_trip()

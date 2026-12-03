"""Send a pulse through the CL1 SDK simulator and verify a synthetic echo spike."""

import cl
from cl.sim import clear_simulator_data_source, set_simulator_data_source

from examples.interfaces.echo_source import ECHO_DELAY_FRAMES, EchoSource


def verify_cl1_round_trip() -> None:
    """Check that the public client receives one spike at the expected frame."""
    # 1. Tell the SDK which class its producer should open for this session.
    set_simulator_data_source(EchoSource)
    try:
        with cl.open() as neurons:
            # 2. Save the frame before sending the pulse so the read covers both events.
            start_frame: int = neurons.timestamp()
            # Channel 8 gets two 160 µs phases: first −1 µA, then +1 µA.
            # Follow this command into EchoSource.on_stim() in echo_source.py.
            neurons.stim(8, cl.StimDesign(160, -1.0, 160, 1.0))
            # 3. Read one second (25,000 frames) starting at the saved frame.
            #    analysis=True exposes the delivered pulses and detected spikes.
            response = neurons.read(25_000, start_frame, analysis=True)
            assert len(response.stims) == 1 and len(response.spikes) == 1
            # 4. Measure the delay from the delivered pulse. The saved start frame
            #    marks the beginning of the observation window.
            pulse, spike = response.stims[0], response.spikes[0]
            assert pulse.channel == spike.channel == 8
            assert spike.timestamp == pulse.timestamp + ECHO_DELAY_FRAMES
            # 5. Read the same event at the boundary of two neighboring windows.
            before_echo = neurons.read(ECHO_DELAY_FRAMES, pulse.timestamp, analysis=True)
            at_echo = neurons.read(1, spike.timestamp, analysis=True)
            assert not before_echo.spikes
            assert [(s.timestamp, s.channel) for s in at_echo.spikes] == [(spike.timestamp, 8)]
            print(f"Channel {spike.channel}: pulse frame {pulse.timestamp}, spike frame {spike.timestamp}")
    finally:
        # 6. Release the registration even if an assertion interrupts the check.
        clear_simulator_data_source()


if __name__ == "__main__":
    verify_cl1_round_trip()

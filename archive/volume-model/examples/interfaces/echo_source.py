"""Provide an importable CL1 data source that echoes a pulse as a synthetic spike."""

from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim
from cl.sim import SimulatorDataSource, SimulatorDataSourceMetadata

ECHO_DELAY_FRAMES: int = 500  # 20 ms on the SDK's 25 kHz frame clock.


class EchoSource(SimulatorDataSource):
    """Emit one delayed spike on the stimulated channel."""

    # The producer consumes events in time order. Past events are available
    # to the client through the SDK buffer after delivery.
    metadata = SimulatorDataSourceMetadata(seekable=False)

    def open(self) -> None:
        """Initialize the pending events inside the SDK producer process."""
        # 1. At session start there are no pulses to echo.
        self.pending_spikes: list[DataSourceSpike] = []

    def on_stim(self, stim: DataSourceStim) -> None:
        """Schedule a response to a committed pulse.

        @param stim: Pulse with its delivered frame, channel and phases.
        @type stim: DataSourceStim
        """
        # 2. Confirm the producer received both phases the client requested.
        assert stim.phase_durations_us == (160, 160)
        assert stim.phase_currents_uA == (-1.0, 1.0)
        # 3. Schedule a synthetic response on the same channel. At 25 kHz,
        #    500 frames place it 20 ms after the actual pulse.
        spike = DataSourceSpike(
            timestamp=stim.timestamp + ECHO_DELAY_FRAMES,
            channel=stim.channel,
        )
        self.pending_spikes.append(spike)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        """Return spikes within the requested half-open frame interval.

        @param from_timestamp: First frame included in this batch.
        @type from_timestamp: int
        @param frame_count: Number of frames requested.
        @type frame_count: int
        @return: Events due in this interval, ordered by frame.
        @rtype: DataSourceBatch
        """
        # 4. For example, a request for 100 frames from 1000 covers 1000–1099.
        stop_frame: int = from_timestamp + frame_count
        due_spikes: list[DataSourceSpike] = []
        future_spikes: list[DataSourceSpike] = []
        for spike in self.pending_spikes:
            # An older echo here would mean we missed its delivery window.
            assert spike.timestamp >= from_timestamp, "Missed the scheduled echo frame"
            if spike.timestamp < stop_frame:
                due_spikes.append(spike)
            else:
                future_spikes.append(spike)
        # 5. Keep later echoes queued. Returning only the due spikes ensures
        #    the next batch cannot deliver the same echo again.
        self.pending_spikes = future_spikes
        return DataSourceBatch(spikes=due_spikes)

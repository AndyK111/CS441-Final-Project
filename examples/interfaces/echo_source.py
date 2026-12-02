"""Provide an importable CL1 data source that echoes a pulse as a synthetic spike."""

from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim
from cl.sim import SimulatorDataSource, SimulatorDataSourceMetadata

ECHO_DELAY_FRAMES: int = 500  # 20 ms on the SDK's 25 kHz frame clock.


class EchoSource(SimulatorDataSource):
    """Emit one delayed spike on the stimulated channel."""

    metadata = SimulatorDataSourceMetadata(seekable=False)

    def open(self) -> None:
        """Initialize the pending events inside the SDK producer process."""
        self.pending_spikes: list[DataSourceSpike] = []

    def on_stim(self, stim: DataSourceStim) -> None:
        """Schedule a response to a committed pulse.

        @param stim: Pulse with its delivered frame, channel and phases.
        @type stim: DataSourceStim
        """
        assert stim.phase_durations_us == (160, 160)
        assert stim.phase_currents_uA == (-1.0, 1.0)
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
        stop_frame: int = from_timestamp + frame_count
        due_spikes: list[DataSourceSpike] = []
        future_spikes: list[DataSourceSpike] = []
        for spike in self.pending_spikes:
            assert spike.timestamp >= from_timestamp, "Missed the scheduled echo frame"
            if spike.timestamp < stop_frame:
                due_spikes.append(spike)
            else:
                future_spikes.append(spike)
        self.pending_spikes = future_spikes
        return DataSourceBatch(spikes=due_spikes)

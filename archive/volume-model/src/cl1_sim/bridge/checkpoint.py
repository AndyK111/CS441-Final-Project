"""Freeze evaluation cultures and collect producer-only evidence for replayed checkpoints."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import brian2 as b2
import numpy as np
from cl.sim import DataSourceBatch, DataSourceSpike
from cleo.utilities import rng

from cl1_sim.bridge.source import CultureDataSource
from cl1_sim.culture.plasticity import set_plasticity_enabled


@dataclass
class CheckpointDataSource(CultureDataSource):
    """Use deterministic public-command replay to rebuild the state at a training boundary."""

    diagnostic_directory: str = ""
    inspect_frames: tuple[int, ...] = ()
    freeze_frame: int | None = None

    def open(self) -> None:
        """Construct the normal source and capture the initial checkpoint if requested."""
        super().open()
        self._visit_boundary(0)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        """Visit configured inspection and freeze frames even when an SDK batch spans one.

        @param from_timestamp: First SDK frame.
        @type from_timestamp: int
        @param frame_count: Positive length of the request.
        @type frame_count: int
        @return: Combined observations from the original source in chronological order.
        @rtype: DataSourceBatch
        """
        end: int = from_timestamp + frame_count
        boundaries = set(self.inspect_frames)
        if self.freeze_frame is not None:
            boundaries.add(self.freeze_frame)
        stops = sorted(frame for frame in boundaries if from_timestamp < frame < end)
        events: list[DataSourceSpike] = []
        for stop in [*stops, end]:
            events.extend(super().read(from_timestamp, stop - from_timestamp).spikes)
            self._visit_boundary(stop)
            from_timestamp = stop
        return DataSourceBatch(spikes=events)

    def _visit_boundary(self, frame: int) -> None:
        """Capture pre-freeze evidence, then disable learning for evaluation.

        @param frame: Completed SDK boundary.
        @type frame: int
        """
        if frame in self.inspect_frames:
            data = self._measure_state(frame)
            path = Path(self.diagnostic_directory) / f"{frame}.json"
            path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        if frame == self.freeze_frame:
            set_plasticity_enabled(self._require_session().culture.synapses, False)

    def _measure_state(self, frame: int) -> dict[str, Any]:
        """Fingerprint replay-sensitive state and measure geometry, connectivity and activity.

        @param frame: Verified SDK boundary.
        @type frame: int
        @return: JSON diagnostics isolated from the decoder and feedback controller.
        @rtype: dict[str, Any]
        """
        session = self._require_session()
        neurons = session.culture.neurons
        synapses = session.culture.synapses
        weights = np.asarray(synapses.weight[:] / b2.mV)
        weight_digest = hashlib.sha256(weights.tobytes()).hexdigest()
        state = hashlib.sha256()
        for variable in (neurons.v, neurons.synaptic_current, neurons.external_current, neurons.lastspike,
                         synapses.pre_trace, synapses.post_trace, synapses.lastupdate, session.culture.spikes.count):
            state.update(np.asarray(variable[:]).tobytes())
        metadata: dict[str, Any] = \
        {
            "frame": frame,
            "neural_us": round(float(session.culture.network.t / b2.us)),
            "state_digest": state.hexdigest(),
            "weight_digest": weight_digest,
            "recording_rng": rng.bit_generator.state,
            "plasticity": bool(synapses.plasticity_enabled[:]),
            "neuron_spikes": int(session.culture.spikes.num_spikes),
            "synapses": len(synapses),
            "mean_out_degree": len(synapses) / len(neurons),
            "weight_histogram": np.histogram(weights, bins=np.linspace(-1, 1, 21))[0].tolist(),
        }
        if frame == 0:
            coords = [np.asarray(axis[:] / b2.um) for axis in (neurons.x, neurons.y, neurons.z)]
            metadata["positions_um"] = np.column_stack(coords).tolist()
            metadata["out_degree"] = np.bincount(synapses.i[:], minlength=len(neurons)).tolist()
        return metadata

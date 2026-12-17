"""Train MetaPlanningDecoder and visualize task vectors after each epoch."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import cast

import numpy as np
import torch

from lead.api.abstract_dataset import NORMAL_SENSOR_VIEW
from lead.policy.transfuser.dataloader.dataset import TransfuserDataset
from lead.policy.transfuser.dataloader.sample import (
    TransfuserForwardBatch,
    TransfuserTrainingSample,
)
from lead.policy.transfuser.network.meta_planning_decoder import MetaPlanningDecoder
from lead.policy.transfuser.transfuser import Transfuser
from lead.training.train import LeadLightningModule, main

LOG = logging.getLogger(__name__)
NUM_TRAJECTORIES = 10
WINDOWS_PER_TRAJECTORY = 20
EMBEDDING_BATCH_SIZE = 5
CONTEXT_INPUTS = (
    "rgb",
    "rasterized_lidar",
    "history_states",
    "history_actions",
    "history_mask",
    "history_rgb",
    "history_lidar",
    "history_sensor_mask",
    "scene_features",
)


class MetaPlanningTrainingModule(LeadLightningModule):
    """Sample separate full windows for visualization, with no optimizer updates."""

    def on_train_epoch_end(self) -> None:
        super().on_train_epoch_end()
        if self.trainer.is_global_zero:
            self._plot_epoch()
        self.trainer.strategy.barrier("meta_planning_tsne")

    def _plot_epoch(self) -> None:
        policy = self._raw_model
        loader = self.trainer.train_dataloader
        assert loader is not None
        dataset = loader.dataset
        assert isinstance(policy, Transfuser)
        assert isinstance(dataset, TransfuserDataset)
        dataset = dataset.with_sensor_history_replay()
        decoder = policy.planning_decoder
        if not isinstance(decoder, MetaPlanningDecoder):
            raise TypeError("Enable policy.transfuser.use_meta_planning_decoder")

        LOG.info("Sampling task z windows for epoch %d", self.current_epoch)
        seed = self.config.training.experiment.seed + self.current_epoch
        rng = np.random.default_rng(seed)
        window_size = policy.config.meta_history_length
        indices_by_log: dict[str, list[int]] = defaultdict(list)
        for index in range(len(dataset)):
            indices_by_log[dataset.sample_log_name(index)].append(index)
        candidates = [
            name
            for name, indices in indices_by_log.items()
            if len(indices) >= WINDOWS_PER_TRAJECTORY
        ]

        labels = []
        vectors = []
        was_training = policy.training
        policy.eval()
        try:
            with (
                torch.inference_mode(),
                self.trainer.precision_plugin.forward_context(),
            ):
                for candidate in rng.permutation(len(candidates)):
                    name = candidates[candidate]
                    samples = []
                    for index in rng.permutation(indices_by_log[name]):
                        sample = dataset.read_sample(int(index), NORMAL_SENSOR_VIEW)
                        if not isinstance(sample, TransfuserTrainingSample):
                            raise TypeError("Expected a TransFuser training sample")
                        mask = sample.history_mask
                        if (
                            mask is not None
                            and mask.size >= window_size
                            and mask[-window_size:].all()
                        ):
                            samples.append(sample)
                        if len(samples) == WINDOWS_PER_TRAJECTORY:
                            break
                    if len(samples) < WINDOWS_PER_TRAJECTORY:
                        continue
                    for start in range(0, len(samples), EMBEDDING_BATCH_SIZE):
                        chunk = samples[start : start + EMBEDDING_BATCH_SIZE]
                        vectors.append(
                            self._encode_windows(policy, decoder, chunk, window_size)
                        )
                    labels.append(name)
                    LOG.info(
                        "Sampled task z windows for %d/%d trajectories: %s",
                        len(labels),
                        NUM_TRAJECTORIES,
                        name,
                    )
                    if len(labels) == NUM_TRAJECTORIES:
                        break
        finally:
            policy.train(was_training)
            # Do not hand the plotter's open LMDBs to next epoch's workers.
            dataset.close_cache_reader()

        if len(labels) != NUM_TRAJECTORIES:
            raise RuntimeError(
                f"Expected {NUM_TRAJECTORIES} trajectories with "
                f"{WINDOWS_PER_TRAJECTORY} valid windows, found {len(labels)}"
            )
        output_dir = self.config.training.experiment.output_dir
        if output_dir is None:
            raise ValueError(
                "MetaPlanningDecoder t-SNE requires a training output directory"
            )
        plot_file = (
            Path(output_dir) / "task_z_tsne" / f"epoch_{self.current_epoch:04d}.png"
        )
        self._save_tsne(
            torch.cat(vectors).numpy(), labels, window_size, seed, plot_file
        )
        LOG.info(
            "Saved task z t-SNE for epoch %d (%d trajectories, %d windows each) to %s",
            self.current_epoch,
            len(labels),
            WINDOWS_PER_TRAJECTORY,
            plot_file,
        )

    def _encode_windows(
        self,
        policy: Transfuser,
        decoder: MetaPlanningDecoder,
        samples: list[TransfuserTrainingSample],
        window_size: int,
    ) -> torch.Tensor:
        collated = TransfuserTrainingSample.collate(samples)
        batch = cast(
            TransfuserForwardBatch,
            {
                key: collated[key].to(self.device)
                for key in CONTEXT_INPUTS
                if key in collated
            },
        )
        if policy.config.meta_use_scene_context and "scene_features" not in batch:
            if "history_rgb" not in batch:
                raise ValueError(
                    "Task z visualization requires replayed camera history"
                )
            past = policy._past_bev(batch)
            bev, _ = policy.backbone(batch)
            batch["scene_features"] = torch.cat(
                (past, policy._pool_bev(bev)[:, None]), dim=1
            )
        if "history_actions" not in batch or "history_mask" not in batch:
            raise ValueError("Task z visualization requires a full history window")
        states = decoder.build_states(batch)[:, -(window_size + 1) :]
        actions = batch["history_actions"][:, -window_size:]
        valid = batch["history_mask"][:, -window_size:]
        task_z, _ = decoder.encode_history(states, actions, valid)
        # The final vector is the encoder's mean over the selected H transitions.
        return task_z[:, -1].float().cpu()

    def _save_tsne(
        self,
        vectors: np.ndarray,
        labels: list[str],
        window_size: int,
        seed: int,
        plot_file: Path,
    ) -> None:
        from matplotlib import colormaps
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from sklearn.manifold import TSNE
        from threadpoolctl import threadpool_limits

        if not np.isfinite(vectors).all():
            raise ValueError("Expected finite task z vectors")
        with threadpool_limits(limits=1):
            xy = TSNE(
                n_components=2,
                perplexity=25,
                init="random",
                learning_rate="auto",
                random_state=seed % (2**32),
                n_jobs=1,
            ).fit_transform(vectors)

        figure = Figure(figsize=(13, 5.8), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        for i, name in enumerate(labels):
            points = xy[i * WINDOWS_PER_TRAJECTORY : (i + 1) * WINDOWS_PER_TRAJECTORY]
            axes.scatter(
                points[:, 0],
                points[:, 1],
                color=colormaps["tab10"](i),
                s=23,
                label=name,
            )
        axes.set(
            title=f"Epoch {self.current_epoch} · Task z ({window_size} transitions per window)",
            xlabel="t-SNE 1",
            ylabel="t-SNE 2",
        )
        axes.legend(
            title="Trajectory",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8,
        )
        plot_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = plot_file.with_suffix(".tmp")
        figure.savefig(temporary, format="png", dpi=160)
        temporary.replace(plot_file)


if __name__ == "__main__":
    if os.environ.get("LEAD_SAFE_SDPA") == "1":
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        LOG.info("Using Flash/math SDPA for masked MetaPlanning attention")
    main(MetaPlanningTrainingModule)

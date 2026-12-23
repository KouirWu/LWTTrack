from pathlib import Path

from .base_trainer import compatible_net_types
from .ltr_trainer import LTRTrainer


def format_kd_epoch_log(
    epoch,
    total,
    track,
    response,
    attention,
    kd_scale,
    lr,
):
    return (
        "[Epoch {:03d}] total={:.4f} track={:.4f} resp_kd={:.4f} "
        "attn_kd={:.4f} kd_scale={:.3f} lr={:.3e}"
    ).format(
        epoch,
        total,
        track,
        response,
        attention,
        kd_scale,
        lr,
    )


def _latest_stat_value(loader_stats, name):
    stat = loader_stats.get(name)
    if stat is None:
        return None
    history = getattr(stat, "history", None)
    if history:
        return float(history[-1])
    if hasattr(stat, "avg"):
        return float(stat.avg)
    if hasattr(stat, "val"):
        return float(stat.val)
    return None


class RWRADTrainer(LTRTrainer):
    """Save the RW-RAD student in the configured output directory."""

    def __init__(
        self,
        actor,
        loaders,
        optimizer,
        settings,
        lr_scheduler,
        cfg,
        output_dir,
        use_amp=False,
    ):
        super().__init__(
            actor,
            loaders,
            optimizer,
            settings,
            lr_scheduler,
            use_amp=use_amp,
        )
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoint_dir = str(self.output_dir)

    def _checkpoint_directory(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return str(self.output_dir)

    def _checkpoint_state(self):
        state = super()._checkpoint_state()
        state["cfg"] = self.cfg
        state["scheduler"] = (
            self.lr_scheduler.state_dict()
            if self.lr_scheduler is not None
            else None
        )
        state.pop("teacher", None)
        state.pop("teacher_net", None)
        return state

    def train_epoch(self):
        super().train_epoch()
        if self.settings.local_rank not in (-1, 0):
            return
        loader_stats = self.stats.get("train")
        if loader_stats is None:
            return
        values = {
            "total": _latest_stat_value(loader_stats, "Loss/total"),
            "track": _latest_stat_value(loader_stats, "Loss/track_gt"),
            "response": _latest_stat_value(loader_stats, "Loss/response_kd"),
            "attention": _latest_stat_value(loader_stats, "Loss/attention_kd"),
            "kd_scale": _latest_stat_value(loader_stats, "RW-RAD/scale"),
        }
        if any(value is None for value in values.values()):
            return
        message = format_kd_epoch_log(
            epoch=self.epoch,
            lr=self.optimizer.param_groups[0]["lr"],
            **values
        )
        print(message)
        with open(self.settings.log_file, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    def load_checkpoint(
        self,
        checkpoint=None,
        fields=None,
        ignore_fields=None,
        load_constructor=False,
    ):
        del fields, ignore_fields, load_constructor
        if checkpoint is None or isinstance(checkpoint, int):
            candidates = self.epoch_checkpoints(self.output_dir)
            if checkpoint is None:
                if not candidates:
                    print("No matching RW-RAD checkpoint file found")
                    return None
                checkpoint_path = candidates[max(candidates)]
            else:
                checkpoint_path = candidates.get(checkpoint)
                if checkpoint_path is None:
                    raise FileNotFoundError(f"No RW-RAD checkpoint found for epoch {checkpoint}")
        else:
            checkpoint_path = Path(checkpoint).expanduser()
            if checkpoint_path.is_dir():
                candidates = self.epoch_checkpoints(checkpoint_path)
                if not candidates:
                    raise FileNotFoundError(
                        "No RW-RAD checkpoint found in {}".format(checkpoint_path)
                    )
                checkpoint_path = candidates[max(candidates)]

        state = self._load_checkpoint_file(str(checkpoint_path))
        net = (
            self.actor.net.module
            if hasattr(self.actor.net, "module")
            else self.actor.net
        )
        expected_type = type(net).__name__
        if state.get("net_type", expected_type) not in compatible_net_types(expected_type):
            raise TypeError(
                "RW-RAD checkpoint network type {} does not match {}".format(
                    state.get("net_type"), expected_type
                )
            )
        net.load_state_dict(state["net"], strict=True)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.lr_scheduler is not None and state.get("scheduler") is not None:
            self.lr_scheduler.load_state_dict(state["scheduler"])
        self.epoch = int(state.get("epoch", 0))
        self.stats = state.get("stats", {})
        print(
            "Loaded RW-RAD checkpoint {} at epoch {}".format(
                checkpoint_path, self.epoch
            )
        )
        return True

    def train_and_save(self, max_epochs, save_name, load_latest=True):
        self.train(
            max_epochs,
            load_latest=load_latest,
            fail_safe=False,
        )
        if self.settings.local_rank in (-1, 0):
            self.save_checkpoint(filename=save_name)
        return self.output_dir / save_name

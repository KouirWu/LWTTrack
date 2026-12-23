import os
import glob
import math
import torch
import traceback
from lib.train.admin import multigpu
from torch.utils.data.distributed import DistributedSampler


def compatible_net_types(net_type):
    return (net_type, "SUTRACK") if net_type == "LWTTrack" else (net_type,)


class BaseTrainer:
    """Base trainer class. Contains functions for training and saving/loading checkpoints.
    Trainer classes should inherit from this one and overload the train_epoch function."""

    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        self.actor = actor
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loaders = loaders

        self.update_settings(settings)

        self.epoch = 0
        self.stats = {}
        self.best_metric_value = None
        self.best_epoch = 0
        self.no_improve_epochs = 0

        self.device = getattr(settings, 'device', None)
        if self.device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() and settings.use_gpu else "cpu")

        self.actor.to(self.device)
        self.settings = settings

    def update_settings(self, settings=None):
        """Updates the trainer settings. Must be called to update internal settings."""
        if settings is not None:
            self.settings = settings

        if self.settings.env.workspace_dir is not None:
            self.settings.env.workspace_dir = os.path.expanduser(self.settings.env.workspace_dir)
            '''2021.1.4 New function: specify checkpoint dir'''
            if self.settings.save_dir is None:
                self._checkpoint_dir = os.path.join(self.settings.env.workspace_dir, 'checkpoints')
            else:
                self._checkpoint_dir = os.path.join(self.settings.save_dir, 'checkpoints')
            print("checkpoints will be saved to %s" % self._checkpoint_dir)

            if self.settings.local_rank in [-1, 0]:
                if not os.path.exists(self._checkpoint_dir):
                    print("Training with multiple GPUs. checkpoints directory doesn't exist. "
                          "Create checkpoints directory")
                    os.makedirs(self._checkpoint_dir)
        else:
            self._checkpoint_dir = None

    def train(self, max_epochs, load_latest=False, fail_safe=True, load_previous_ckpt=False, distill=False):
        """Do training for the given number of epochs.
        args:
            max_epochs - Max number of training epochs,
            load_latest - Bool indicating whether to resume from latest epoch.
            fail_safe - Bool indicating whether the training to automatically restart in case of any crashes.
        """

        epoch = -1
        num_tries = 1
        for i in range(num_tries):
            try:
                if load_latest:
                    self.load_checkpoint()
                if load_previous_ckpt:
                    directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path_prv)
                    self.load_state_dict(directory)
                if distill:
                    directory_teacher = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path_teacher)
                    self.load_state_dict(directory_teacher, distill=True)
                if self._early_stopping_reached():
                    print(f"Early stopping already reached at epoch {self.epoch}. Best epoch was {self.best_epoch}.")
                    break
                for epoch in range(self.epoch+1, max_epochs+1):
                    self.epoch = epoch

                    self.train_epoch()

                    if self.lr_scheduler is not None:
                        if self.settings.scheduler_type != 'cosine':
                            self.lr_scheduler.step()
                        else:
                            self.lr_scheduler.step(epoch - 1)
                    should_stop = self._update_best_and_early_stop()
                    if self._should_save_epoch(epoch, max_epochs, self.settings):
                        if self._checkpoint_dir:
                            if self.settings.local_rank in [-1, 0]:
                                self.save_checkpoint()
                    if should_stop:
                        break
            except:
                print('Training crashed at epoch {}'.format(epoch))
                if fail_safe:
                    self.epoch -= 1
                    load_latest = True
                    print('Traceback for the error!')
                    print(traceback.format_exc())
                    print('Restarting training from last epoch ...')
                else:
                    raise

        print('Finished training!')

    @staticmethod
    def _should_save_epoch(epoch, max_epochs, settings):
        initial_epochs = getattr(settings, "save_initial_epochs", [])
        if epoch in initial_epochs:
            return True
        if getattr(settings, "save_every_epoch", False):
            return True

        save_interval = int(getattr(settings, "save_interval", 10))
        if save_interval > 0 and epoch % save_interval == 0:
            return True

        save_last_epochs = int(getattr(settings, "save_last_epochs", 10))
        return save_last_epochs > 0 and epoch > (max_epochs - save_last_epochs)

    def train_epoch(self):
        raise NotImplementedError

    def _checkpoint_state(self):
        """Saves a checkpoint of the network and other variables."""

        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__
        state = {
            'epoch': self.epoch,
            'actor_type': actor_type,
            'net_type': net_type,
            'net': net.state_dict(),
            'net_info': getattr(net, 'info', None),
            'constructor': getattr(net, 'constructor', None),
            'optimizer': self.optimizer.state_dict(),
            'stats': self.stats,
            'best_metric_value': self.best_metric_value,
            'best_epoch': self.best_epoch,
            'no_improve_epochs': self.no_improve_epochs,
            'settings': self.settings
        }

        if getattr(self, "use_amp", False):
            state["amp_scaler"] = self.scaler.state_dict()
        return state

    def _checkpoint_directory(self):
        directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path)
        print(directory)
        if not os.path.exists(directory):
            print("directory doesn't exist. creating...")
            os.makedirs(directory)
        return directory

    def epoch_checkpoints(self, directory=None):
        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net
        prefixes = compatible_net_types(type(net).__name__)
        if directory is None:
            directory = os.path.join(self._checkpoint_dir, self.settings.project_path)
        files_by_epoch = {}
        # Keep the current filename when the same epoch exists in both formats.
        for prefix in reversed(prefixes):
            for path in glob.glob(os.path.join(directory, f"{prefix}_ep*.pth.tar")):
                epoch = os.path.basename(path)[len(prefix) + 3 : -len(".pth.tar")]
                if epoch.isdecimal():
                    files_by_epoch[int(epoch)] = path
        return files_by_epoch

    def save_checkpoint(self, filename=None):
        """Saves a network checkpoint file.

        If filename is None, use the epoch-based name. Otherwise write the
        checkpoint to the provided filename inside this run's checkpoint dir.
        """
        state = self._checkpoint_state()
        net_type = state['net_type']
        directory = self._checkpoint_directory()

        if filename is None:
            tmp_file_path = '{}/{}_ep{:04d}.tmp'.format(directory, net_type, self.epoch)
            file_path = '{}/{}_ep{:04d}.pth.tar'.format(directory, net_type, self.epoch)
        else:
            tmp_file_path = '{}/{}.tmp'.format(directory, filename)
            file_path = '{}/{}'.format(directory, filename)

        # First save as a tmp file
        torch.save(state, tmp_file_path)

        # Now rename to actual checkpoint. os.rename seems to be atomic if files are on same filesystem. Not 100% sure
        os.replace(tmp_file_path, file_path)

    @staticmethod
    def _load_checkpoint_file(checkpoint_path):
        """Load local training checkpoints that include optimizer/stat objects."""
        try:
            return torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except TypeError:
            return torch.load(checkpoint_path, map_location='cpu')

    def _get_epoch_metric(self, metric_name):
        if "/" in metric_name:
            loader_name, stat_name = metric_name.split("/", 1)
            loader_stats = self.stats.get(loader_name)
            if loader_stats is not None and stat_name in loader_stats:
                return self._stat_value(loader_stats[stat_name])

        for loader_stats in self.stats.values():
            if loader_stats is not None and metric_name in loader_stats:
                return self._stat_value(loader_stats[metric_name])
        return None

    @staticmethod
    def _stat_value(stat):
        history = getattr(stat, "history", None)
        if history:
            return float(history[-1])
        if hasattr(stat, "avg"):
            return float(stat.avg)
        if hasattr(stat, "val"):
            return float(stat.val)
        return None

    @staticmethod
    def _metric_improved(current, best, mode, min_delta):
        if best is None:
            return True
        if mode == "min":
            return current < best - min_delta
        if mode == "max":
            return current > best + min_delta
        raise ValueError("Unsupported best metric mode: {}".format(mode))

    def _update_best_and_early_stop(self):
        save_cfg = getattr(self.settings, "save_best", None)
        early_cfg = getattr(self.settings, "early_stopping", None)
        save_enabled = bool(getattr(save_cfg, "ENABLE", False))
        early_enabled = bool(getattr(early_cfg, "ENABLE", False))
        if not save_enabled and not early_enabled:
            return False

        metric_name = getattr(save_cfg, "METRIC", None) if save_enabled else getattr(early_cfg, "METRIC", None)
        mode = getattr(save_cfg, "MODE", None) if save_enabled else getattr(early_cfg, "MODE", None)
        min_delta = float(getattr(save_cfg, "MIN_DELTA", 0.0)) if save_enabled else float(getattr(early_cfg, "MIN_DELTA", 0.0))
        metric_value = self._get_epoch_metric(metric_name)
        if metric_value is None or not math.isfinite(metric_value):
            print("Best/early-stop metric '{}' is unavailable or non-finite at epoch {}.".format(
                metric_name, self.epoch))
            return False

        improved = self._metric_improved(metric_value, self.best_metric_value, mode, min_delta)
        if improved:
            self.best_metric_value = metric_value
            self.best_epoch = self.epoch
            self.no_improve_epochs = 0
            if save_enabled and self._checkpoint_dir and self.settings.local_rank in [-1, 0]:
                filename = getattr(save_cfg, "FILENAME", "LWTTrack_best.pth.tar")
                self.save_checkpoint(filename=filename)
                print("Saved best checkpoint at epoch {} with {}={:.6f}".format(
                    self.epoch, metric_name, metric_value))
        else:
            self.no_improve_epochs += 1

        if self._early_stopping_reached():
            print("Early stopping at epoch {}. Best epoch {} had {}={:.6f}.".format(
                self.epoch, self.best_epoch, metric_name, self.best_metric_value))
            return True
        return False

    def _early_stopping_reached(self):
        early_cfg = getattr(self.settings, "early_stopping", None)
        patience = int(getattr(early_cfg, "PATIENCE", 0))
        return (getattr(early_cfg, "ENABLE", False) and patience > 0
                and self.no_improve_epochs >= patience)

    def load_checkpoint(self, checkpoint = None, fields = None, ignore_fields = None, load_constructor = False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """

        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        net_type = type(net).__name__

        if checkpoint is None:
            # Load most recent checkpoint
            checkpoints = self.epoch_checkpoints()
            if checkpoints:
                checkpoint_path = checkpoints[max(checkpoints)]
            else:
                print('No matching checkpoint file found')
                return
        elif isinstance(checkpoint, int):
            # Checkpoint is the epoch number
            checkpoint_path = self.epoch_checkpoints().get(checkpoint)
            if checkpoint_path is None:
                raise FileNotFoundError(f"No checkpoint found for epoch {checkpoint}")
        elif isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(glob.glob('{}/*_ep*.pth.tar'.format(checkpoint)))
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception('No checkpoint found')
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        checkpoint_dict = self._load_checkpoint_file(checkpoint_path)

        if checkpoint_dict['net_type'] not in compatible_net_types(net_type):
            raise ValueError('Network is not of correct type.')

        if fields is None:
            fields = checkpoint_dict.keys()
        if ignore_fields is None:
            ignore_fields = ['settings']

            # Never load the scheduler. It exists in older checkpoints.
        ignore_fields.extend(['lr_scheduler', 'constructor', 'net_type', 'actor_type', 'net_info'])

        # Load all fields
        for key in fields:
            if key in ignore_fields:
                continue
            if key == 'net':
                net.load_state_dict(checkpoint_dict[key])
            elif key == 'optimizer':
                self.optimizer.load_state_dict(checkpoint_dict[key])
            elif key == 'amp_scaler':
                if getattr(self, "use_amp", False):
                    self.scaler.load_state_dict(checkpoint_dict[key])
            else:
                setattr(self, key, checkpoint_dict[key])

        # Set the net info
        if load_constructor and 'constructor' in checkpoint_dict and checkpoint_dict['constructor'] is not None:
            net.constructor = checkpoint_dict['constructor']
        if 'net_info' in checkpoint_dict and checkpoint_dict['net_info'] is not None:
            net.info = checkpoint_dict['net_info']

        # Update the epoch in lr scheduler
        if 'epoch' in fields:
            if self.lr_scheduler is not None:
                self.lr_scheduler.last_epoch = self.epoch
        # 2021.1.10 Update the epoch in data_samplers
            for loader in self.loaders:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
        return True

    def load_state_dict(self, checkpoint=None, distill=False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """
        if distill:
            net = self.actor.net_teacher.module if multigpu.is_multi_gpu(self.actor.net_teacher) \
                else self.actor.net_teacher
        else:
            net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        net_type = type(net).__name__

        if isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(glob.glob('{}/*_ep*.pth.tar'.format(checkpoint)))
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception('No checkpoint found')
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        print("Loading pretrained model from ", checkpoint_path)
        checkpoint_dict = self._load_checkpoint_file(checkpoint_path)
        #chenxin temporarily shut down chenxin
        # assert net_type == checkpoint_dict['net_type'], 'Network is not of correct type.'

        missing_k, unexpected_k = net.load_state_dict(checkpoint_dict["net"], strict=False)
        print("previous checkpoint is loaded.")
        print("missing keys: ", missing_k)
        print("unexpected keys:", unexpected_k)
        self._validate_fcp_pretrained_keys(missing_k, unexpected_k)

        return True

    def _validate_fcp_pretrained_keys(self, missing_keys, unexpected_keys):
        cfg = getattr(self.actor, "cfg", None)
        model_cfg = getattr(cfg, "MODEL", None)
        fcp_cfg = getattr(model_cfg, "FCP", None)
        temporal_prior_cfg = getattr(model_cfg, "TRIRTP", None)
        fcp_enabled = bool(getattr(fcp_cfg, "ENABLE", False))
        temporal_prior_enabled = bool(getattr(temporal_prior_cfg, "ENABLE", False))
        if not (fcp_enabled or temporal_prior_enabled):
            return

        data_cfg = getattr(cfg, "DATA", None)
        language_disabled = not bool(getattr(data_cfg, "MULTI_MODAL_LANGUAGE", True))
        allowed_missing_parts = []
        if fcp_enabled:
            allowed_missing_parts.append("vfp_prompt")
        if temporal_prior_enabled:
            allowed_missing_parts.append("temporal_prior")
        bad_missing = [
            key for key in missing_keys
            if not any(part in key for part in allowed_missing_parts)
        ]
        bad_unexpected = [
            key for key in unexpected_keys
            if not (language_disabled and key.startswith("text_encoder."))
        ]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                "Adaptation warm-start only allows missing configured adaptation parameters and optional "
                "unexpected text_encoder parameters when language is disabled. "
                "Bad missing keys: {}. Bad unexpected keys: {}.".format(
                    bad_missing, bad_unexpected
                )
            )

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
from torch.nn.functional import l1_loss
from torch.nn.parallel import DistributedDataParallel as DDP

from lib.config.lwttrack.config import load_lwttrack_cfg_isolated
from lib.models.lwttrack import build_lwttrack
from lib.train.actors import RWRADActor
from lib.train.admin.settings import Settings
from lib.train.base_functions import (
    build_dataloaders,
    get_optimizer_scheduler,
    update_settings,
)
from lib.train.trainers import RWRADTrainer
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss


def project_root():
    return Path(__file__).resolve().parents[2]


def resolve_project_path(path, root=None):
    path = Path(os.path.expanduser(str(path)))
    if path.is_absolute():
        return path
    return (Path(root) if root is not None else project_root()) / path


def resolve_rw_rad_output_paths(cfg, config_name, root=None):
    root = Path(root) if root is not None else project_root()
    checkpoint_dir = resolve_project_path(cfg.SAVE.OUTPUT_DIR, root)
    log_file = root / "logs" / "rw_rad-{}.log".format(config_name)
    return checkpoint_dir, log_file


def _checkpoint_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("net", "state_dict", "model", "student_net"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(
        "Unsupported checkpoint type: {}".format(type(checkpoint).__name__)
    )


def _strip_module_prefix(state_dict):
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }
    return state_dict


def load_model_checkpoint(
    model,
    checkpoint_path,
    model_name,
    allow_text_encoder_mismatch=False,
):
    checkpoint_path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _strip_module_prefix(_checkpoint_state_dict(checkpoint))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_unexpected = []
    if allow_text_encoder_mismatch:
        allowed_unexpected = [
            key for key in unexpected if key.startswith("text_encoder.")
        ]
    bad_unexpected = [
        key for key in unexpected if key not in allowed_unexpected
    ]
    if missing or bad_unexpected:
        raise RuntimeError(
            "{} checkpoint mismatch. Missing: {}. Unexpected: {}".format(
                model_name,
                missing,
                bad_unexpected,
            )
        )
    print("Loaded {} checkpoint: {}".format(model_name, checkpoint_path))


def freeze_teacher(teacher):
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def validate_rw_rad_stage_modules(cfg):
    if bool(cfg.MODEL.FCP.ENABLE):
        raise ValueError("The RW-RAD student must keep FCP disabled")
    if bool(cfg.MODEL.TRIRTP.ENABLE):
        raise ValueError("The RW-RAD student must keep TriRTP disabled")
def _build_settings(cfg, config_name, save_dir, local_rank, use_lmdb):
    settings = Settings()
    settings.description = "LWTTrack L224-to-B224 RW-RAD"
    settings.script_name = "rw_rad"
    settings.config_name = config_name
    settings.project_path = "train/rw_rad/{}".format(config_name)
    settings.local_rank = local_rank
    settings.save_dir = str(Path(save_dir).resolve())
    settings.use_lmdb = bool(use_lmdb)
    update_settings(settings, cfg)
    return settings


def _teacher_config(cfg, root):
    teacher_cfg = load_lwttrack_cfg_isolated(
        str(resolve_project_path(cfg.MODEL.TEACHER_CFG, root))
    )
    teacher_cfg.DATA.MULTI_MODAL_LANGUAGE = cfg.DATA.MULTI_MODAL_LANGUAGE
    if "CMOTB" in teacher_cfg.DATA.USE_NLP:
        teacher_cfg.DATA.USE_NLP.CMOTB = False
    return teacher_cfg


def _objective_and_weights(cfg):
    objective = {
        "giou": giou_loss,
        "l1": l1_loss,
        "focal": FocalLoss(),
        "cls": BCEWithLogitsLoss(),
        "task_cls": CrossEntropyLoss(),
    }
    loss_weight = {
        "giou": cfg.TRAIN.GIOU_WEIGHT,
        "l1": cfg.TRAIN.L1_WEIGHT,
        "focal": 1.0,
        "cls": cfg.TRAIN.CE_WEIGHT,
        "task_cls": cfg.TRAIN.TASK_CE_WEIGHT,
    }
    return objective, loss_weight


def run_rw_rad_training(
    config_name="lwttrack_student",
    save_dir="./output",
    local_rank=-1,
    use_lmdb=False,
):
    root = project_root()
    cfg_path = root / "experiments" / "lwttrack" / "{}.yaml".format(config_name)
    cfg = load_lwttrack_cfg_isolated(str(cfg_path))
    validate_rw_rad_stage_modules(cfg)
    if not bool(cfg.RW_RAD.ENABLE):
        raise ValueError("RW-RAD requires RW_RAD.ENABLE=true")
    if cfg.DATA.TRAIN.DATASETS_NAME != ["CMOTB_train"]:
        raise ValueError("RW-RAD training requires CMOTB_train")

    settings = _build_settings(
        cfg,
        config_name,
        save_dir,
        local_rank,
        use_lmdb,
    )
    output_dir, log_file = resolve_rw_rad_output_paths(cfg, config_name, root)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    settings.output_dir = str(output_dir)
    settings.log_file = str(log_file)
    loader_train = build_dataloaders(cfg, settings)

    teacher_cfg = _teacher_config(cfg, root)
    student = build_lwttrack(cfg)
    teacher = build_lwttrack(teacher_cfg)
    load_model_checkpoint(
        student,
        resolve_project_path(cfg.MODEL.STUDENT_PRETRAIN, root),
        model_name="student",
        allow_text_encoder_mismatch=not cfg.DATA.MULTI_MODAL_LANGUAGE,
    )
    load_model_checkpoint(
        teacher,
        resolve_project_path(cfg.MODEL.TEACHER_PRETRAIN, root),
        model_name="teacher",
        allow_text_encoder_mismatch=not teacher_cfg.DATA.MULTI_MODAL_LANGUAGE,
    )
    freeze_teacher(teacher)

    if local_rank >= 0:
        device = torch.device("cuda:{}".format(local_rank))
    else:
        device = torch.device("cuda:0")
    student.to(device)
    teacher.to(device)
    if local_rank >= 0:
        student = DDP(
            student,
            broadcast_buffers=False,
            device_ids=[local_rank],
            find_unused_parameters=False,
        )
    settings.device = device

    objective, loss_weight = _objective_and_weights(cfg)
    actor = RWRADActor(
        net=student,
        teacher_net=teacher,
        objective=objective,
        loss_weight=loss_weight,
        settings=settings,
        cfg=cfg,
        teacher_cfg=teacher_cfg,
    )
    optimizer, scheduler = get_optimizer_scheduler(student, cfg)
    trainer = RWRADTrainer(
        actor=actor,
        loaders=[loader_train],
        optimizer=optimizer,
        settings=settings,
        lr_scheduler=scheduler,
        cfg=cfg,
        output_dir=output_dir,
        use_amp=bool(cfg.TRAIN.AMP),
    )

    print("Teacher trainable parameter tensors: {}".format(
        sum(parameter.requires_grad for parameter in teacher.parameters())
    ))
    print("Student trainable parameter tensors: {}".format(
        sum(parameter.requires_grad for parameter in student.parameters())
    ))
    print("Teacher training mode: {}".format(teacher.training))
    final_path = trainer.train_and_save(
        cfg.TRAIN.EPOCH,
        cfg.SAVE.SAVE_NAME,
        load_latest=True,
    )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if local_rank in (-1, 0):
        print("Saved LWTTrack student checkpoint: {}".format(final_path))
    return final_path

import os
from collections import OrderedDict

import numpy as np
import torch

from lib.test.utils.load_text import load_text
from lib.train.admin import env_settings
from lib.train.data import jpeg4py_loader

from .base_video_dataset import BaseVideoDataset


class CMOTB(BaseVideoDataset):
    """CMOTB-Easy dataset adapter for LWTTrack training."""

    def __init__(self, root=None, image_loader=jpeg4py_loader, split="train", seq_ids=None,
                 sequence_names=None, multi_modal_vision=False,
                 multi_modal_language=False, use_nlp=False):
        if root is None:
            root = getattr(env_settings(), "cmotb_dir", "data/CMOTB-Easy")
        if split not in ("train", "test"):
            raise ValueError("Unsupported CMOTB split: {}".format(split))
        super().__init__("CMOTB", root, image_loader)
        self.split = split
        self.multi_modal_vision = multi_modal_vision
        self.multi_modal_language = multi_modal_language
        self.use_nlp = use_nlp
        self.sequence_list = self._get_sequence_list(split)
        if sequence_names is not None:
            if seq_ids is not None:
                raise ValueError("Use either seq_ids or sequence_names, not both")
            unknown = sorted(set(sequence_names) - set(self.sequence_list))
            if unknown:
                raise ValueError(
                    "Unknown CMOTB sequence name(s): {}".format(unknown)
                )
            self.sequence_list = list(sequence_names)
        if seq_ids is not None:
            self.sequence_list = [self.sequence_list[i] for i in seq_ids]

    def get_name(self):
        return "cmotb"

    def has_class_info(self):
        return False

    def has_occlusion_info(self):
        return False

    def _get_sequence_list(self, split):
        list_path = os.path.join(self.root, "{}.txt".format(split))
        with open(list_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, "dataset", "RGBNIR", self.sequence_list[seq_id])

    def _read_bb_anno(self, seq_path):
        anno_path = os.path.join(seq_path, "groundtruth_rect.txt")
        bbox = load_text(anno_path, delimiter=("\t", ",", " "), dtype=np.float32)
        if bbox.ndim == 1:
            bbox = bbox.reshape(-1, 4)
        return torch.tensor(bbox, dtype=torch.float32)

    def _read_state_anno(self, seq_path, frame_count):
        state_path = os.path.join(seq_path, "rgb-nir.txt")
        if not os.path.isfile(state_path):
            return None
        state = load_text(
            state_path,
            delimiter=("\t", ",", " "),
            dtype=np.int64,
        ).reshape(-1)
        if len(state) != frame_count:
            raise ValueError(
                "CMOTB state count {} does not match frame count {} in {}".format(
                    len(state), frame_count, seq_path
                )
            )
        return torch.tensor(state, dtype=torch.long)

    def _read_nlp(self, seq_path):
        nlp_path = os.path.join(seq_path, "nlp.txt")
        if not os.path.isfile(nlp_path):
            return ""
        with open(nlp_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    def _get_frame_path(self, seq_path, frame_id):
        return os.path.join(seq_path, "img", "{:06d}.jpg".format(frame_id + 1))

    def _get_frame(self, seq_path, frame_id):
        frame = self.image_loader(self._get_frame_path(seq_path, frame_id))
        if self.multi_modal_vision:
            frame = np.concatenate((frame, frame), axis=-1)
        return frame

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        output = {"bbox": bbox, "valid": valid, "visible": visible}
        state = self._read_state_anno(seq_path, len(bbox))
        if state is not None:
            output["state"] = state
        if self.multi_modal_language and self.use_nlp:
            output["nlp"] = self._read_nlp(seq_path)
        return output

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)
        frame_list = [self._get_frame(seq_path, f_id) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            if key == "nlp":
                anno_frames[key] = [value for _ in frame_ids]
            else:
                anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        object_meta = OrderedDict({"object_class_name": None,
                                   "motion_class": None,
                                   "major_class": None,
                                   "root_class": None,
                                   "motion_adverb": None})

        return frame_list, anno_frames, object_meta

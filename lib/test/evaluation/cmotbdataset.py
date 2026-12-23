import os

import numpy as np

from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList
from lib.test.utils.load_text import load_text


class CMOTBDataset(BaseDataset):
    """CMOTB split loader."""

    def __init__(self, split='test', base_path=None, hard_base_path=None,
                 hard_sequence_list=None, joint_sequence_list=None):
        super().__init__()
        if split not in ('train', 'test', 'hard', 'joint'):
            raise ValueError("Unsupported CMOTB split: {}".format(split))
        self.split = split
        self.base_path = base_path or self.env_settings.cmotb_path
        self.hard_base_path = hard_base_path or os.environ.get(
            'CMOTB_HARD_PATH', 'data/CMOTB_Hard')
        self.hard_sequence_list = hard_sequence_list or os.environ.get(
            'CMOTB_HARD_LIST',
            os.path.join(self.base_path, 'CMOTB_Toolkit', 'Evaluation_Tools', 'Hard',
                         'sequence_evaluation_config', 'all_dataset.txt'))
        self.joint_sequence_list = joint_sequence_list or os.environ.get(
            'CMOTB_JOINT_LIST',
            os.path.join(self.base_path, 'CMOTB_Toolkit', 'Evaluation_Tools', 'Joint',
                         'sequence_evaluation_config', 'all_dataset.txt'))
        self.sequence_paths = {}
        self.sequence_list = self._get_sequence_list()

    def __len__(self):
        return len(self.sequence_list)

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(sequence_name) for sequence_name in self.sequence_list])

    def _load_rgb_nir_state(self, sequence_name):
        sequence_path = self._sequence_path(sequence_name)
        if sequence_name in self.sequence_paths:
            state_paths = ('modality.tag', 'rgb-nir.txt')
        else:
            state_paths = ('rgb-nir.txt', 'modality.tag')

        for state_name in state_paths:
            state_path = os.path.join(sequence_path, state_name)
            if os.path.isfile(state_path):
                return load_text(state_path, delimiter=('\t', ',', ' '), dtype=np.int64).reshape(-1)
        return None

    def _sequence_path(self, sequence_name):
        return self.sequence_paths.get(
            sequence_name,
            os.path.join(self.base_path, 'dataset', 'RGBNIR', sequence_name))

    def _construct_sequence(self, sequence_name):
        sequence_path = self._sequence_path(sequence_name)
        frames_path = os.path.join(sequence_path, 'img')
        anno_path = os.path.join(sequence_path, 'groundtruth_rect.txt')

        ground_truth_rect = load_text(anno_path, delimiter=('\t', ',', ' '), dtype=np.float64)
        if ground_truth_rect.ndim == 1:
            ground_truth_rect = ground_truth_rect.reshape(-1, 4)

        rgb_nir_state = self._load_rgb_nir_state(sequence_name)
        if rgb_nir_state is not None and len(rgb_nir_state) != ground_truth_rect.shape[0]:
            print(
                "WARNING: Sequence {} modality state length {} != groundtruth_rect length {}; ignoring state".format(
                    sequence_name, len(rgb_nir_state), ground_truth_rect.shape[0]))
            rgb_nir_state = None

        nlp_path = os.path.join(sequence_path, 'nlp.txt')
        language_query = None
        if os.path.isfile(nlp_path):
            with open(nlp_path, 'r') as f:
                nlp_text = f.read().strip()
            if nlp_text:
                language_query = nlp_text

        frames_list = self._build_frames_list(frames_path, ground_truth_rect.shape[0])
        target_visible = np.ones(ground_truth_rect.shape[0], dtype=bool)

        seq = Sequence(
            sequence_name,
            frames_list,
            'cmotb',
            ground_truth_rect.reshape(-1, 4),
            object_class='unknown',
            target_visible=target_visible,
            language_query=language_query,
        )
        seq.rgb_nir_state = rgb_nir_state
        return seq

    @staticmethod
    def _build_frames_list(frames_path, num_frames):
        six_digit = os.path.join(frames_path, '000001.jpg')
        four_digit = os.path.join(frames_path, '0001.jpg')
        if os.path.isfile(six_digit):
            return [os.path.join(frames_path, '{:06d}.jpg'.format(i)) for i in range(1, num_frames + 1)]
        if os.path.isfile(four_digit):
            return [os.path.join(frames_path, '{:04d}.jpg'.format(i)) for i in range(1, num_frames + 1)]
        frames = sorted(
            os.path.join(frames_path, name)
            for name in os.listdir(frames_path)
            if name.lower().endswith(('.jpg', '.jpeg', '.png'))
        )
        if len(frames) != num_frames:
            raise FileNotFoundError(
                "Expected {} frames under {}, found {}".format(num_frames, frames_path, len(frames)))
        return frames

    def _get_sequence_list(self):
        if self.split == 'hard':
            hard_paths = self._get_hard_sequence_paths()
            self.sequence_paths.update(hard_paths)
            sequence_list = self._read_sequence_list(self.hard_sequence_list)
            self._validate_hard_sequences(sequence_list, hard_paths)
            return sequence_list

        if self.split == 'joint':
            hard_paths = self._get_hard_sequence_paths()
            self.sequence_paths.update(hard_paths)
            if os.path.isfile(self.joint_sequence_list):
                sequence_list = self._read_sequence_list(self.joint_sequence_list)
            else:
                sequence_list = (
                    self._read_sequence_list(os.path.join(self.base_path, 'test.txt')) +
                    self._read_sequence_list(self.hard_sequence_list)
                )
            self._validate_joint_sequences(sequence_list, hard_paths)
            return sequence_list

        return self._read_sequence_list(os.path.join(self.base_path, '{}.txt'.format(self.split)))

    @staticmethod
    def _read_sequence_list(list_path):
        with open(list_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    def _get_hard_sequence_paths(self):
        sequence_paths = {}
        if not os.path.isdir(self.hard_base_path):
            raise FileNotFoundError("CMOTB hard root not found: {}".format(self.hard_base_path))

        for group_name in sorted(os.listdir(self.hard_base_path)):
            group_path = os.path.join(self.hard_base_path, group_name)
            if not os.path.isdir(group_path):
                continue
            for sequence_name in sorted(os.listdir(group_path)):
                sequence_path = os.path.join(group_path, sequence_name)
                if not os.path.isfile(os.path.join(sequence_path, 'groundtruth_rect.txt')):
                    continue
                if sequence_name in sequence_paths:
                    raise ValueError("Duplicate CMOTB hard sequence: {}".format(sequence_name))
                sequence_paths[sequence_name] = sequence_path
        return sequence_paths

    def _validate_hard_sequences(self, sequence_list, hard_paths):
        missing = [sequence_name for sequence_name in sequence_list if sequence_name not in hard_paths]
        if missing:
            raise FileNotFoundError("CMOTB hard sequences not found: {}".format(missing[:10]))

    def _validate_joint_sequences(self, sequence_list, hard_paths):
        missing = []
        for sequence_name in sequence_list:
            easy_path = os.path.join(self.base_path, 'dataset', 'RGBNIR', sequence_name)
            if sequence_name not in hard_paths and not os.path.isdir(easy_path):
                missing.append(sequence_name)
        if missing:
            raise FileNotFoundError("CMOTB joint sequences not found: {}".format(missing[:10]))

from lib.test.tracker.basetracker import BaseTracker
import copy

import numpy as np
import torch
from lib.test.tracker.utils import sample_target, transform_image_to_crop
import cv2
from lib.utils.box_ops import box_xywh_to_xyxy, box_xyxy_to_cxcywh
from lib.test.utils.hann import hann2d
from lib.models.lwttrack import build_lwttrack
from lib.test.tracker.utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.test.tracker.tri_state_template_pool import TriStateTemplatePool, build_template_pool


def _normalize_dataset_name(dataset_name):
    dataset_name = dataset_name.upper()
    if 'GOT10K' in dataset_name:
        return 'GOT10K'
    if 'LASOT' in dataset_name:
        return 'LASOT'
    if dataset_name.startswith('CMOTB'):
        return 'CMOTB'
    if 'OTB' in dataset_name:
        return 'TNL2K'
    return dataset_name


def _dataset_setting(settings, dataset_name):
    if hasattr(settings, dataset_name):
        return settings[dataset_name]
    return settings.DEFAULT


def _filter_text_encoder_state_dict(state_dict):
    return {k: v for k, v in state_dict.items() if not k.startswith("text_encoder.")}


def _load_checkpoint_net(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return checkpoint['net']


class LWTTrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(LWTTrack, self).__init__(params)
        self.cfg = params.cfg
        DATASET_NAME = dataset_name.upper()
        MAPPED_DATASET_NAME = _normalize_dataset_name(DATASET_NAME)
        build_multi_modal_language = _dataset_setting(
            self.cfg.TEST.MULTI_MODAL_LANGUAGE, MAPPED_DATASET_NAME)

        network_cfg = self.cfg
        if not build_multi_modal_language and getattr(self.cfg.DATA, "MULTI_MODAL_LANGUAGE", False):
            network_cfg = copy.deepcopy(self.cfg)
            network_cfg.DATA.MULTI_MODAL_LANGUAGE = False

        network = build_lwttrack(network_cfg)
        if build_multi_modal_language and getattr(network, 'text_encoder', None) is None:
            raise ModuleNotFoundError(
                "CLIP is required when MULTI_MODAL_LANGUAGE is enabled. Install it with "
                "`pip install git+https://github.com/openai/CLIP.git`, or disable "
                "MULTI_MODAL_LANGUAGE/USE_NLP for this experiment."
            )

        state_dict = _load_checkpoint_net(self.params.checkpoint)
        if not build_multi_modal_language:
            state_dict = _filter_text_encoder_state_dict(state_dict)
        network.load_state_dict(state_dict, strict=True)
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = Preprocessor()
        self.state = None

        self.fx_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.ENCODER.STRIDE
        if self.cfg.TEST.WINDOW == True: # for window penalty
            self.output_window = hann2d(torch.tensor([self.fx_sz, self.fx_sz]).long(), centered=True).cuda()

        self.num_template = self.cfg.TEST.NUM_TEMPLATES

        self.debug = params.debug
        self.frame_id = 0
        # online update settings
        if hasattr(self.cfg.TEST.UPDATE_INTERVALS, DATASET_NAME):
            self.update_intervals = self.cfg.TEST.UPDATE_INTERVALS[DATASET_NAME]
        else:
            self.update_intervals = self.cfg.TEST.UPDATE_INTERVALS.DEFAULT
        print("Update interval is: ", self.update_intervals)

        if hasattr(self.cfg.TEST.UPDATE_THRESHOLD, DATASET_NAME):
            self.update_threshold = self.cfg.TEST.UPDATE_THRESHOLD[DATASET_NAME]
        else:
            self.update_threshold = self.cfg.TEST.UPDATE_THRESHOLD.DEFAULT
        print("Update threshold is: ", self.update_threshold)

        # mapping similar datasets
        DATASET_NAME = MAPPED_DATASET_NAME

        # multi modal vision
        if hasattr(self.cfg.TEST.MULTI_MODAL_VISION, DATASET_NAME):
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION[DATASET_NAME]
        else:
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION.DEFAULT
        print("MULTI_MODAL_VISION is: ", self.multi_modal_vision)

        #multi modal language
        if hasattr(self.cfg.TEST.MULTI_MODAL_LANGUAGE, DATASET_NAME):
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE[DATASET_NAME]
        else:
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT
        print("MULTI_MODAL_LANGUAGE is: ", self.multi_modal_language)

        #using nlp information
        if hasattr(self.cfg.TEST.USE_NLP, DATASET_NAME):
            self.use_nlp = self.cfg.TEST.USE_NLP[DATASET_NAME]
        else:
            self.use_nlp = self.cfg.TEST.USE_NLP.DEFAULT
        print("USE_NLP is: ", self.use_nlp)

        if not self.multi_modal_language and hasattr(self.network, 'text_encoder') and self.network.text_encoder is not None:
            del self.network.text_encoder
            self.network.text_encoder = None
            torch.cuda.empty_cache()
            print("Text encoder removed to save GPU memory")

        self.task_index_batch = None

        self.tri_state_template_pool = TriStateTemplatePool(
            self.cfg,
            update_intervals=self.update_intervals,
            update_threshold=self.update_threshold,
        )
        self.use_template_pool = self.tri_state_template_pool.use_template_pool
        self.use_tri_state = self.tri_state_template_pool.use_tri_state
        self._sync_template_pool_config_attrs(self.tri_state_template_pool)
        self._sync_template_pool_state(self.tri_state_template_pool)


    def initialize(self, image, info: dict):

        # get the initial templates
        z_patch_arr, resize_factor = sample_target(image, info['init_bbox'], self.params.template_factor,
                                       output_sz=self.params.template_size)
        z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        if self.multi_modal_vision and (template.size(1) == 3):
            template = torch.cat((template, template), axis=1)
        self.template_list = [template] * self.num_template

        self.state = info['init_bbox']
        prev_box_crop = transform_image_to_crop(torch.tensor(info['init_bbox']),
                                                torch.tensor(info['init_bbox']),
                                                resize_factor,
                                                torch.Tensor([self.params.template_size, self.params.template_size]),
                                                normalize=True)
        self.template_anno_list = [prev_box_crop.to(template.device).unsqueeze(0)] * self.num_template
        self.frame_id = 0

        if self.use_template_pool:
            self.template_list, self.template_anno_list = self.tri_state_template_pool.initialize(
                template,
                prev_box_crop.to(template.device).unsqueeze(0),
            )
            self._sync_template_pool_state(self.tri_state_template_pool)

        # language information
        if self.multi_modal_language:
            if self.use_nlp:
                init_nlp = info.get("init_nlp")
            else:
                init_nlp = None
            text_data, _ = self.extract_token_from_nlp_clip(init_nlp)
            text_data = text_data.unsqueeze(0).to(template.device)
            with torch.no_grad():
                self.text_src = self.network.forward_textencoder(text_data=text_data)
        else:
            self.text_src = None


    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor = sample_target(image, self.state, self.params.search_factor,
                                                   output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        if self.multi_modal_vision and (search.size(1) == 3):
            search = torch.cat((search, search), axis=1)
        search_list = [search]

        if self.use_template_pool:
            self.template_list, self.template_anno_list = self.tri_state_template_pool.refresh_templates(self.frame_id)
            self._sync_template_pool_state(self.tri_state_template_pool)

        # run the encoder
        with torch.no_grad():
            enc_opt = self.network.forward_encoder(self.template_list,
                                                   search_list,
                                                   self.template_anno_list,
                                                   self.text_src,
                                                   self.task_index_batch)
        self._update_joint_template_pool_state()

        # run the decoder
        with torch.no_grad():
            out_dict = self.network.forward_decoder(feature=enc_opt)

        # add hann windows
        pred_score_map = out_dict['score_map']
        if self.cfg.TEST.WINDOW == True: # for window penalty
            response = self.output_window * pred_score_map
        else:
            response = pred_score_map
        if 'size_map' in out_dict.keys():
            pred_boxes, conf_score = self.network.decoder.cal_bbox(response, out_dict['size_map'],
                                                                   out_dict['offset_map'], return_score=True)
        else:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(response,
                                                                   out_dict['offset_map'],
                                                                   return_score=True)
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # update the template
        if self.use_template_pool:
            if self.tri_state_template_pool.should_update(conf_score, self.frame_id):
                template, template_anno = self._build_template(image)
                self.tri_state_template_pool.add_template(
                    template, template_anno, self.frame_id, conf_score
                )
                self._sync_template_pool_state(self.tri_state_template_pool)
        elif self.num_template > 1:
            if (self.frame_id % self.update_intervals == 0) and (conf_score > self.update_threshold):
                z_patch_arr, resize_factor = sample_target(image, self.state, self.params.template_factor,
                                                           output_sz=self.params.template_size)
                template = self.preprocessor.process(z_patch_arr)
                if self.multi_modal_vision and (template.size(1) == 3):
                    template = torch.cat((template, template), axis=1)
                self.template_list.append(template)
                if len(self.template_list) > self.num_template:
                    self.template_list.pop(1)

                prev_box_crop = transform_image_to_crop(torch.tensor(self.state),
                                                        torch.tensor(self.state),
                                                        resize_factor,
                                                        torch.Tensor(
                                                            [self.params.template_size, self.params.template_size]),
                                                        normalize=True)
                self.template_anno_list.append(prev_box_crop.to(template.device).unsqueeze(0))
                if len(self.template_anno_list) > self.num_template:
                    self.template_anno_list.pop(1)

        # for debug
        if image.shape[-1] == 6:
            image_show = image[:,:,:3]
        else:
            image_show = image
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image_show, cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1),int(y1)), (int(x1+w),int(y1+h)), color=(0,0,255), thickness=2)
            cv2.imshow('vis', image_BGR)
            cv2.waitKey(1)

        return {"target_bbox": self.state,
                "best_score": conf_score}

    def _build_template(self, image):
        z_patch_arr, resize_factor = sample_target(image, self.state, self.params.template_factor,
                                                   output_sz=self.params.template_size)
        template = self.preprocessor.process(z_patch_arr)
        if self.multi_modal_vision and (template.size(1) == 3):
            template = torch.cat((template, template), axis=1)
        prev_box_crop = transform_image_to_crop(torch.tensor(self.state),
                                                torch.tensor(self.state),
                                                resize_factor,
                                                torch.Tensor([self.params.template_size, self.params.template_size]),
                                                normalize=True)
        template_anno = prev_box_crop.to(template.device).unsqueeze(0)
        return template, template_anno

    def _add_template_to_pool(self, image, score):
        template, template_anno = self._build_template(image)
        manager = self._template_pool_module()
        manager.add_template(template, template_anno, self.frame_id, score)
        self._sync_template_pool_state(manager)

    def _should_update_template_pool(self, score):
        manager = self._template_pool_module()
        self._sync_template_pool_module(manager)
        return manager.should_update(score, self.frame_id)

    def _update_stable_tri_state(self, state_pred):
        manager = self._template_pool_module()
        manager.update_stable_state(state_pred)
        self._sync_template_pool_state(manager)

    def _update_joint_template_pool_state(self):
        manager = self._template_pool_module()
        if not getattr(manager, "use_joint_state", False):
            return None
        temporal_prior = getattr(
            getattr(getattr(self.network, "encoder", None), "body", None),
            "temporal_prior",
            None,
        )
        logits = getattr(temporal_prior, "last_search_state_logits", None)
        if logits is None:
            return None
        probability = torch.softmax(logits.detach(), dim=-1)
        manager.update_joint_state_prob(probability)
        self._sync_template_pool_state(manager)
        return probability

    def _refresh_pool_templates(self):
        manager = self._template_pool_module()
        self.template_list, self.template_anno_list = manager.refresh_templates(self.frame_id)
        self._sync_template_pool_state(manager)

    def _aggregate_dual_pool_template(self):
        manager = self._template_pool_module()
        self._sync_template_pool_module(manager)
        return manager.aggregate_dual_pool_template(self.frame_id)

    def _active_pool(self):
        manager = self._template_pool_module()
        self._sync_template_pool_module(manager)
        return manager.active_pool()

    def _build_template_pool(self, pool_cfg):
        return build_template_pool(pool_cfg)

    def _template_pool_module(self):
        manager = getattr(self, "tri_state_template_pool", None)
        if manager is not None:
            return manager

        manager = TriStateTemplatePool.__new__(TriStateTemplatePool)
        defaults = {
            "template_pool": getattr(self, "template_pool", None),
            "use_template_pool": getattr(self, "use_template_pool", False),
            "template_pool_update_on_state_change": getattr(self, "template_pool_update_on_state_change", False),
            "template_pool_update_on_interval": getattr(self, "template_pool_update_on_interval", True),
            "template_pool_state_stable_frames": getattr(self, "template_pool_state_stable_frames", 1),
            "template_pool_state_switch_cooldown": getattr(self, "template_pool_state_switch_cooldown", 0),
            "template_pool_initialize_dynamic_with_static": getattr(self, "template_pool_initialize_dynamic_with_static", True),
            "template_pool_use_valid_weight_for_update": getattr(self, "template_pool_use_valid_weight_for_update", False),
            "template_pool_use_state_confidence_for_update": getattr(self, "template_pool_use_state_confidence_for_update", False),
            "template_pool_state_confidence_threshold": getattr(self, "template_pool_state_confidence_threshold", 0.0),
            "template_pool_invalid_prob_threshold": getattr(self, "template_pool_invalid_prob_threshold", 1.0),
            "update_intervals": getattr(self, "update_intervals", 1),
            "update_threshold": getattr(self, "update_threshold", 0.0),
            "use_joint_state": getattr(self, "use_joint_state", False),
            "use_tri_state": getattr(self, "use_tri_state", False),
            "pool_rgb": getattr(self, "pool_rgb", None),
            "pool_nir": getattr(self, "pool_nir", None),
            "use_dual_pool": getattr(self, "use_dual_pool", False),
            "last_template_update_state": getattr(self, "last_template_update_state", None),
            "prev_state": getattr(self, "prev_state", 0),
            "raw_state": getattr(self, "raw_state", getattr(self, "prev_state", 0)),
            "last_raw_state": getattr(self, "last_raw_state", None),
            "state_stable_count": getattr(self, "state_stable_count", 1),
            "state_switch_stable_count": getattr(self, "state_switch_stable_count", None),
            "prev_valid_weight": getattr(self, "prev_valid_weight", 1.0),
            "prev_state_prob": getattr(self, "prev_state_prob", None),
        }
        for key, value in defaults.items():
            setattr(manager, key, value)
        if manager.prev_state_prob is None:
            import numpy as np
            manager.prev_state_prob = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.tri_state_template_pool = manager
        return manager

    def _sync_template_pool_module(self, manager):
        for key in (
            "template_pool",
            "use_template_pool",
            "template_pool_update_on_state_change",
            "template_pool_update_on_interval",
            "template_pool_state_stable_frames",
            "template_pool_state_switch_cooldown",
            "template_pool_initialize_dynamic_with_static",
            "template_pool_use_valid_weight_for_update",
            "template_pool_use_state_confidence_for_update",
            "template_pool_state_confidence_threshold",
            "template_pool_invalid_prob_threshold",
            "update_intervals",
            "update_threshold",
            "use_joint_state",
            "use_tri_state",
            "pool_rgb",
            "pool_nir",
            "use_dual_pool",
            "last_template_update_state",
            "prev_state",
            "raw_state",
            "last_raw_state",
            "state_stable_count",
            "state_switch_stable_count",
            "prev_valid_weight",
            "prev_state_prob",
        ):
            if hasattr(self, key):
                setattr(manager, key, getattr(self, key))

    def _sync_template_pool_config_attrs(self, manager):
        for key in (
            "template_pool",
            "use_template_pool",
            "template_pool_update_on_state_change",
            "template_pool_update_on_interval",
            "template_pool_state_stable_frames",
            "template_pool_state_switch_cooldown",
            "template_pool_initialize_dynamic_with_static",
            "template_pool_use_valid_weight_for_update",
            "template_pool_use_state_confidence_for_update",
            "template_pool_state_confidence_threshold",
            "template_pool_invalid_prob_threshold",
            "pool_rgb",
            "pool_nir",
            "use_dual_pool",
            "use_joint_state",
        ):
            setattr(self, key, getattr(manager, key))

    def _sync_template_pool_state(self, manager):
        for key in (
            "last_template_update_state",
            "prev_state",
            "raw_state",
            "last_raw_state",
            "state_stable_count",
            "state_switch_stable_count",
            "prev_valid_weight",
            "prev_state_prob",
        ):
            setattr(self, key, getattr(manager, key))

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def extract_token_from_nlp_clip(self, nlp):
        if nlp is None:
            nlp_ids = torch.zeros(77, dtype=torch.long)
            nlp_masks = torch.zeros(77, dtype=torch.long)
        else:
            try:
                import clip
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "CLIP is required only when NLP text is enabled. Install it with "
                    "`pip install git+https://github.com/openai/CLIP.git`, or disable "
                    "MULTI_MODAL_LANGUAGE/USE_NLP for this experiment."
                ) from exc
            nlp_ids = clip.tokenize(nlp).squeeze(0)
            nlp_masks = (nlp_ids == 0).long()
        return nlp_ids, nlp_masks

def get_tracker_class():
    return LWTTrack

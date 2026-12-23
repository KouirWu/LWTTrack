from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from lib.utils.heapmap_utils import generate_heatmap


class LWTTrack_Actor(BaseActor):
    """LWTTrack tracking and TriRTP state-supervision losses."""

    def __init__(
        self,
        net,
        objective,
        loss_weight,
        settings,
        cfg,
    ):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg
        self.multi_modal_language = cfg.DATA.MULTI_MODAL_LANGUAGE

    def __call__(self, data):
        student_outputs = self.forward_pass(data)
        tracking_loss, status = self.compute_losses(student_outputs, data)

        total_loss = tracking_loss
        state_loss = tracking_loss.new_zeros(())
        temporal_cfg = getattr(self.cfg.MODEL, "TRIRTP", None)
        if (
            temporal_cfg is not None
            and bool(getattr(temporal_cfg, "JOINT_STATE_ENABLE", False))
            and "template_state_logits" in student_outputs
            and "template_state" in data
            and "search_state" in data
        ):
            state_loss = self._joint_state_loss(student_outputs, data)
            total_loss = total_loss + float(temporal_cfg.STATE_LOSS_WEIGHT) * state_loss
        status["Loss/state"] = state_loss.detach().item()
        status["Loss/total"] = total_loss.detach().item()
        temporal_prior = self._temporal_prior(self.net)
        if temporal_prior is not None and temporal_prior.last_state_gate is not None:
            status["TriRTP/base_reliability"] = temporal_prior.last_base_reliability.mean().item()
            status["TriRTP/state_gate"] = temporal_prior.last_state_gate.mean().item()
            reliability = getattr(
                getattr(getattr(self.net, "module", self.net).encoder, "body", None),
                "last_temporal_prior_reliability",
                None,
            )
            if reliability is not None:
                status["TriRTP/reliability"] = reliability.mean().item()
                status["TriRTP/low_reliability"] = (reliability < 0.1).float().mean().item()

        return total_loss, status

    def forward_pass(self, data, network=None, model_cfg=None):
        network = self.net if network is None else network
        model_cfg = self.cfg if model_cfg is None else model_cfg

        batch_size = data["search_images"].shape[1]
        search_list = data["search_images"].view(
            -1, *data["search_images"].shape[2:]
        ).split(batch_size, dim=0)
        template_list = data["template_images"].view(
            -1, *data["template_images"].shape[2:]
        ).split(batch_size, dim=0)
        template_anno_list = data["template_anno"].view(
            -1, *data["template_anno"].shape[2:]
        ).split(batch_size, dim=0)

        if model_cfg.DATA.MULTI_MODAL_LANGUAGE:
            text = data["nlp_ids"].permute(1, 0)
            text_src = network(text_data=text, mode="text")
        else:
            text_src = None

        task_index_batch = [
            model_cfg.MODEL.TASK_INDEX[key.upper()] for key in data["dataset"]
        ]
        task_index_batch = torch.tensor(
            task_index_batch,
            dtype=torch.long,
            device=data["search_images"].device,
        )

        encoder_output = network(
            template_list=template_list,
            search_list=search_list,
            template_anno_list=template_anno_list,
            text_src=text_src,
            task_index=task_index_batch,
            mode="encoder",
        )
        outputs, task_class_output = network(feature=encoder_output, mode="decoder")
        outputs["task_class"] = task_class_output.view(
            -1, task_class_output.size(-1)
        )
        outputs["task_class_label"] = task_index_batch
        temporal_prior = self._temporal_prior(network)
        if temporal_prior is not None and temporal_prior.joint_state:
            outputs["template_state_logits"] = temporal_prior.last_template_state_logits
            outputs["search_state_logits"] = temporal_prior.last_search_state_logits
        return outputs

    @staticmethod
    def _temporal_prior(network):
        root = getattr(network, "module", network)
        return getattr(
            getattr(getattr(root, "encoder", None), "body", None),
            "temporal_prior",
            None,
        )

    def _state_classification_loss(self, logits, labels):
        temporal_cfg = getattr(
            getattr(getattr(self, "cfg", None), "MODEL", None),
            "TRIRTP",
            None,
        )
        loss_type = str(getattr(temporal_cfg, "STATE_LOSS_TYPE", "ce")).lower()
        class_weight = getattr(temporal_cfg, "STATE_CLASS_WEIGHT", None)
        weight = None
        if class_weight is not None:
            weight = logits.new_tensor(list(class_weight))
            if weight.numel() != logits.size(-1):
                raise ValueError("STATE_CLASS_WEIGHT must match the number of states")
        if loss_type == "ce":
            return torch.nn.functional.cross_entropy(logits, labels, weight=weight)
        if loss_type != "focal":
            raise ValueError("Unsupported state loss type: {}".format(loss_type))
        gamma = float(getattr(temporal_cfg, "STATE_FOCAL_GAMMA", 2.0))
        probability = logits.softmax(dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
        ce = torch.nn.functional.cross_entropy(
            logits,
            labels,
            weight=weight,
            reduction="none",
        )
        return (((1.0 - probability) ** gamma) * ce).mean()

    def _joint_state_loss(self, outputs, data):
        template_logits = outputs["template_state_logits"]
        search_logits = outputs["search_state_logits"]
        template_labels = torch.as_tensor(
            data["template_state"],
            device=template_logits.device,
            dtype=torch.long,
        )
        search_labels = torch.as_tensor(
            data["search_state"],
            device=search_logits.device,
            dtype=torch.long,
        )

        batch_size, template_count = template_logits.shape[:2]
        if tuple(template_labels.shape) == (template_count, batch_size):
            template_labels = template_labels.transpose(0, 1)
        if tuple(template_labels.shape) != (batch_size, template_count):
            raise ValueError("template_state labels do not match joint-state logits")

        if tuple(search_labels.shape) == (1, batch_size):
            search_labels = search_labels.transpose(0, 1)
        search_labels = search_labels.reshape(batch_size, -1)
        if search_labels.size(1) != 1:
            raise ValueError("joint-state supervision currently requires one search frame")

        return 0.5 * (
            self._state_classification_loss(
                template_logits.reshape(-1, template_logits.size(-1)),
                template_labels.reshape(-1),
            )
            + self._state_classification_loss(search_logits, search_labels[:, 0])
        )

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        task_weight = self.loss_weight["task_cls"]
        with torch.set_grad_enabled(torch.is_grad_enabled() and task_weight != 0):
            task_cls_loss = self.objective["task_cls"](
                pred_dict["task_class"], pred_dict["task_class_label"]
            )

        gt_bbox = gt_dict["search_anno"][-1]
        gt_gaussian_maps = generate_heatmap(
            gt_dict["search_anno"],
            self.cfg.DATA.SEARCH.SIZE,
            self.cfg.MODEL.ENCODER.STRIDE,
        )
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        pred_boxes = pred_dict["pred_boxes"]
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = (
            box_xywh_to_xyxy(gt_bbox)[:, None, :]
            .repeat((1, num_queries, 1))
            .view(-1, 4)
            .clamp(min=0.0, max=1.0)
        )
        try:
            giou_loss, iou = self.objective["giou"](pred_boxes_vec, gt_boxes_vec)
        except Exception:
            giou_loss = torch.tensor(0.0, device=pred_boxes.device)
            iou = torch.tensor(0.0, device=pred_boxes.device)

        l1_loss = self.objective["l1"](pred_boxes_vec, gt_boxes_vec)
        if "score_map" in pred_dict:
            location_loss = self.objective["focal"](
                pred_dict["score_map"], gt_gaussian_maps
            )
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)

        tracking_loss = (
            self.loss_weight["giou"] * giou_loss
            + self.loss_weight["l1"] * l1_loss
            + self.loss_weight["focal"] * location_loss
        )
        loss = tracking_loss + task_weight * task_cls_loss if task_weight else tracking_loss

        if return_status:
            mean_iou = iou.detach().mean()
            status = {
                "Loss/total": loss.item(),
                "Loss/giou": giou_loss.item(),
                "Loss/l1": l1_loss.item(),
                "Loss/location": location_loss.item(),
                "Loss/task_class": task_cls_loss.item(),
                "IoU": mean_iou.item(),
            }
            if task_weight == 0:
                status["Loss/tracking"] = tracking_loss.item()
            return loss, status
        return loss

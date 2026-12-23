"""
Encoder modules: we use ITPN for the encoder.
"""

from torch import nn
from lib.utils.misc import is_main_process
from lib.models.lwttrack import fastitpn as fastitpn_module



class EncoderBase(nn.Module):

    def __init__(self, encoder: nn.Module, train_encoder: bool, open_layers: list, num_channels: int):
        super().__init__()
        open_blocks = open_layers[2:]
        open_items = open_layers[0:2]
        for name, parameter in encoder.named_parameters():

            if not train_encoder:
                freeze = True
                for open_block in open_blocks:
                    if open_block in name:
                        freeze = False
                if name in open_items:
                    freeze = False
                if freeze == True:
                    parameter.requires_grad_(False)  # here should allow users to specify which layers to freeze !

        self.body = encoder
        self.num_channels = num_channels

    def forward(self, template_list, search_list, template_anno_list, text_src, task_index):
        xs = self.body(template_list, search_list, template_anno_list, text_src, task_index)
        return xs

class Encoder(EncoderBase):
    """ViT encoder."""
    def __init__(self, name: str,
                 train_encoder: bool,
                 search_size: int,
                 template_size: int,
                 open_layers: list,
                 cfg=None):
        temporal_prior_cfg = getattr(cfg.MODEL, "TRIRTP", None)
        use_temporal_prior = bool(getattr(temporal_prior_cfg, "ENABLE", False))
        if "fastitpn" in name.lower():
            encoder = getattr(fastitpn_module, name)(
                pretrained=is_main_process(),
                search_size=search_size,
                template_size=template_size,
                drop_rate=0.0,
                drop_path_rate=0.1,
                attn_drop_rate=0.0,
                init_values=0.1,
                drop_block_rate=None,
                use_mean_pooling=True,
                grad_ckpt=False,
                cls_token=cfg.MODEL.ENCODER.CLASS_TOKEN,
                pos_type=cfg.MODEL.ENCODER.POS_TYPE,
                token_type_indicate=cfg.MODEL.ENCODER.TOKEN_TYPE_INDICATE,
                pretrain_type = cfg.MODEL.ENCODER.PRETRAIN_TYPE,
                patchembed_init = cfg.MODEL.ENCODER.PATCHEMBED_INIT,
                use_fcp=cfg.MODEL.FCP.ENABLE,
                fcp_prompt_length=cfg.MODEL.FCP.PROMPT_LENGTH,
                fcp_fourier_ratio=cfg.MODEL.FCP.FOURIER_RATIO,
                fcp_fourier_mode=cfg.MODEL.FCP.FOURIER_MODE,
                fcp_locations=cfg.MODEL.FCP.LOCATIONS,
                fcp_cross_layer=cfg.MODEL.FCP.CROSS_LAYER,
                fcp_init_scale=cfg.MODEL.FCP.INIT_SCALE,
                fcp_prompt_dropout=cfg.MODEL.FCP.DROPOUT,
                use_temporal_prior=use_temporal_prior,
                temporal_prior_num_tokens=getattr(temporal_prior_cfg, "NUM_TOKENS", 4),
                temporal_prior_hidden_ratio=getattr(temporal_prior_cfg, "HIDDEN_RATIO", 2.0),
                temporal_prior_dropout=getattr(temporal_prior_cfg, "DROPOUT", 0.0),
                temporal_prior_joint_state=getattr(temporal_prior_cfg, "JOINT_STATE_ENABLE", False),
                temporal_prior_num_states=getattr(temporal_prior_cfg, "NUM_STATES", 3),
                temporal_prior_state_gate_mode=getattr(temporal_prior_cfg, "STATE_GATE_MODE", "dot_product"),
                temporal_prior_state_gate_min=getattr(temporal_prior_cfg, "STATE_GATE_MIN", 0.0),
                temporal_prior_detach_state_prob=getattr(temporal_prior_cfg, "DETACH_STATE_PROB", False),
            )
            if "itpnb" in name:
                num_channels = 512
            elif "itpnl" in name:
                num_channels = 768
            elif "itpnt" in name:
                num_channels = 384
            elif "itpns" in name:
                num_channels = 384
            else:
                num_channels = 512
        else:
            raise ValueError()
        super().__init__(encoder, train_encoder, open_layers, num_channels)



def build_encoder(cfg):
    train_encoder = (cfg.TRAIN.ENCODER_MULTIPLIER > 0) and (cfg.TRAIN.FREEZE_ENCODER == False)
    encoder = Encoder(cfg.MODEL.ENCODER.TYPE, train_encoder,
                      cfg.DATA.SEARCH.SIZE,
                      cfg.DATA.TEMPLATE.SIZE,
                      cfg.TRAIN.ENCODER_OPEN, cfg)
    return encoder

from easydict import EasyDict as edict
import yaml
import os
import copy

'''
LWTTrack
'''
cfg = edict()

# MODEL
cfg.MODEL = edict()
cfg.MODEL.STUDENT_CFG = ""
cfg.MODEL.TEACHER_CFG = ""
cfg.MODEL.STUDENT_PRETRAIN = ""
cfg.MODEL.TEACHER_PRETRAIN = ""

# TAKS_INDEX
cfg.MODEL.TASK_NUM=5 #should be the largest index number + 1
cfg.MODEL.TASK_INDEX = edict() # index for tasks
cfg.MODEL.TASK_INDEX.VASTTRACK = 0
cfg.MODEL.TASK_INDEX.LASOT = 0
cfg.MODEL.TASK_INDEX.TRACKINGNET = 0
cfg.MODEL.TASK_INDEX.GOT10K = 0
cfg.MODEL.TASK_INDEX.COCO = 0
cfg.MODEL.TASK_INDEX.TNL2K = 1
cfg.MODEL.TASK_INDEX.DEPTHTRACK = 2
cfg.MODEL.TASK_INDEX.VISEVENT = 4
cfg.MODEL.TASK_INDEX.CMOTB = 3


# MODEL.LANGUAGE
cfg.MODEL.TEXT_ENCODER = edict()
cfg.MODEL.TEXT_ENCODER.TYPE = 'ViT-L/14' # clip: ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px

# MODEL.ENCODER
cfg.MODEL.ENCODER = edict()
cfg.MODEL.ENCODER.TYPE = "fastitpnb" # encoder model
cfg.MODEL.ENCODER.DROP_PATH = 0
cfg.MODEL.ENCODER.PRETRAIN_TYPE = "pretrained/itpn/fast_itpn_base_clipl_e1600.pt" #
cfg.MODEL.ENCODER.PATCHEMBED_INIT = "halfcopy" # copy, halfcopy, random
cfg.MODEL.ENCODER.USE_CHECKPOINT = False # to save the memory.
cfg.MODEL.ENCODER.STRIDE = 14
cfg.MODEL.ENCODER.POS_TYPE = 'index' # type of loading the positional encoding. "interpolate" or "index".
cfg.MODEL.ENCODER.TOKEN_TYPE_INDICATE = True # add a token_type_embedding to indicate the search, template_foreground, template_background
cfg.MODEL.ENCODER.CLASS_TOKEN = True # class token

# MODEL.FCP
cfg.MODEL.FCP = edict()
cfg.MODEL.FCP.ENABLE = False
cfg.MODEL.FCP.PROMPT_LENGTH = 10
cfg.MODEL.FCP.FOURIER_RATIO = 0.2
cfg.MODEL.FCP.FOURIER_MODE = "serial"
cfg.MODEL.FCP.LOCATIONS = [3, 7, 11, 15, 19, 23]
cfg.MODEL.FCP.CROSS_LAYER = True
cfg.MODEL.FCP.INIT_SCALE = 1e-3
cfg.MODEL.FCP.DROPOUT = 0.0

# MODEL.TRIRTP
cfg.MODEL.TRIRTP = edict()
cfg.MODEL.TRIRTP.ENABLE = False
cfg.MODEL.TRIRTP.NUM_TOKENS = 4
cfg.MODEL.TRIRTP.HIDDEN_RATIO = 2.0
cfg.MODEL.TRIRTP.DROPOUT = 0.0
cfg.MODEL.TRIRTP.JOINT_STATE_ENABLE = False
cfg.MODEL.TRIRTP.NUM_STATES = 3
cfg.MODEL.TRIRTP.STATE_LOSS_WEIGHT = 0.1
cfg.MODEL.TRIRTP.STATE_GATE_MODE = "dot_product"
cfg.MODEL.TRIRTP.STATE_GATE_MIN = 0.0
cfg.MODEL.TRIRTP.DETACH_STATE_PROB = False
cfg.MODEL.TRIRTP.STATE_LOSS_TYPE = "ce"
cfg.MODEL.TRIRTP.STATE_FOCAL_GAMMA = 2.0
cfg.MODEL.TRIRTP.STATE_CLASS_WEIGHT = [1.0, 1.0, 1.0]

# Dedicated RW-RAD student training.
cfg.RW_RAD = edict()
cfg.RW_RAD.ENABLE = False
cfg.RW_RAD.TEMPERATURE = 2.0
cfg.RW_RAD.RESPONSE_KD_WEIGHT = 1.0
cfg.RW_RAD.ATTENTION_KD_WEIGHT = 5.0
cfg.RW_RAD.KD_WARMUP_EPOCH = 5
cfg.RW_RAD.FEATURE_LAYERS_STUDENT = [3, 6, 9]
cfg.RW_RAD.FEATURE_LAYERS_TEACHER = [3, 6, 9]

# MODEL.DECODER
cfg.MODEL.DECODER = edict()
cfg.MODEL.DECODER.TYPE = "CENTER" # MLP, CORNER, CENTER
cfg.MODEL.DECODER.NUM_CHANNELS = 256
cfg.MODEL.DECODER.CONV_TYPE = "normal" # normal: 3*3 conv, small: 1*1 conv, only for the center head for now.
cfg.MODEL.DECODER.XAVIER_INIT = True

# MODEL.TASK_DECODER
cfg.MODEL.TASK_DECODER = edict()
cfg.MODEL.TASK_DECODER.NUM_CHANNELS = 256
cfg.MODEL.TASK_DECODER.FEATURE_TYPE = "average" # class: using class token, average: average the feature, text: using the text token

# TRAIN
cfg.TRAIN = edict()
cfg.TRAIN.LR = 0.0001
cfg.TRAIN.WEIGHT_DECAY = 0.0001
cfg.TRAIN.EPOCH = 180
cfg.TRAIN.LR_DROP_EPOCH = 144
cfg.TRAIN.BATCH_SIZE = 32
cfg.TRAIN.NUM_WORKER = 8
cfg.TRAIN.OPTIMIZER = "ADAMW"
cfg.TRAIN.ENCODER_MULTIPLIER = 0.1  # encoder's LR = this factor * LR
cfg.TRAIN.FREEZE_ENCODER = False # for freezing the parameters of encoder
cfg.TRAIN.ENCODER_OPEN = [] # only for debug, open some layers of encoder when FREEZE_ENCODER is True
cfg.TRAIN.CE_WEIGHT = 1.0 # weight for cross-entropy loss
cfg.TRAIN.GIOU_WEIGHT = 2.0
cfg.TRAIN.L1_WEIGHT = 5.0
cfg.TRAIN.TASK_CE_WEIGHT = 1.0
cfg.TRAIN.PRINT_INTERVAL = 50 # interval to print the training log
cfg.TRAIN.GRAD_CLIP_NORM = 0.1
cfg.TRAIN.FIX_BN = False
cfg.TRAIN.AMP = False
cfg.TRAIN.SAVE_INITIAL_EPOCHS = []
cfg.TRAIN.SAVE_INTERVAL = 10
cfg.TRAIN.SAVE_LAST_EPOCHS = 10
# TRAIN.SCHEDULER
cfg.TRAIN.SCHEDULER = edict()
cfg.TRAIN.SCHEDULER.TYPE = "step"
cfg.TRAIN.SCHEDULER.DECAY_RATE = 0.1
cfg.TRAIN.TYPE = "normal" # normal, peft, fft, text_frozen
cfg.TRAIN.PRETRAINED_PATH = None
cfg.TRAIN.SAVE_BEST = edict()
cfg.TRAIN.SAVE_BEST.ENABLE = False
cfg.TRAIN.SAVE_BEST.METRIC = "train/Loss/total"
cfg.TRAIN.SAVE_BEST.MODE = "min"
cfg.TRAIN.SAVE_BEST.MIN_DELTA = 0.0
cfg.TRAIN.SAVE_BEST.FILENAME = "LWTTrack_best.pth.tar"
cfg.TRAIN.EARLY_STOPPING = edict()
cfg.TRAIN.EARLY_STOPPING.ENABLE = False
cfg.TRAIN.EARLY_STOPPING.METRIC = "train/Loss/total"
cfg.TRAIN.EARLY_STOPPING.MODE = "min"
cfg.TRAIN.EARLY_STOPPING.MIN_DELTA = 0.0
cfg.TRAIN.EARLY_STOPPING.PATIENCE = 10

# DATA
cfg.DATA = edict()
cfg.DATA.DATASET = ""
cfg.DATA.MEAN = [0.485, 0.456, 0.406]
cfg.DATA.STD = [0.229, 0.224, 0.225]
cfg.DATA.MAX_SAMPLE_INTERVAL = 200
cfg.DATA.SAMPLER_MODE = "order"
cfg.DATA.LOADER = "tracking"
cfg.DATA.MULTI_MODAL_VISION = True # vision multi-modal
cfg.DATA.MULTI_MODAL_LANGUAGE = True # language multi-modal
cfg.DATA.USE_NLP = edict() # using the text of the dataset
cfg.DATA.USE_NLP.LASOT = False
cfg.DATA.USE_NLP.GOT10K = False
cfg.DATA.USE_NLP.COCO = False
cfg.DATA.USE_NLP.TRACKINGNET = False
cfg.DATA.USE_NLP.VASTTRACK = False
cfg.DATA.USE_NLP.REFCOCOG = False
cfg.DATA.USE_NLP.TNL2K = False
cfg.DATA.USE_NLP.OTB99 = False
cfg.DATA.USE_NLP.DEPTHTRACK = False
cfg.DATA.USE_NLP.VISEVENT = False
cfg.DATA.USE_NLP.CMOTB = False
# DATA.TRAIN
cfg.DATA.TRAIN = edict()
cfg.DATA.TRAIN.DATASETS_NAME = ["CMOTB_train"]
cfg.DATA.TRAIN.DATASETS_RATIO = [1]
cfg.DATA.TRAIN.CMOTB_ROOT = ""
cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 60000
# DATA.SEARCH
cfg.DATA.SEARCH = edict()
cfg.DATA.SEARCH.NUMBER = 1  #number of search region, only support 1 for now.
cfg.DATA.SEARCH.SIZE = 256
cfg.DATA.SEARCH.FACTOR = 4.0
cfg.DATA.SEARCH.CENTER_JITTER = 3.5
cfg.DATA.SEARCH.SCALE_JITTER = 0.5
# DATA.TEMPLATE
cfg.DATA.TEMPLATE = edict()
cfg.DATA.TEMPLATE.NUMBER = 1
cfg.DATA.TEMPLATE.SIZE = 128
cfg.DATA.TEMPLATE.FACTOR = 2.0
cfg.DATA.TEMPLATE.CENTER_JITTER = 0
cfg.DATA.TEMPLATE.SCALE_JITTER = 0

# SAVE
cfg.SAVE = edict()
cfg.SAVE.OUTPUT_DIR = "output"
cfg.SAVE.SAVE_NAME = "LWTTrack.pth.tar"

# TEST
cfg.TEST = edict()
cfg.TEST.TEMPLATE_FACTOR = 4.0
cfg.TEST.TEMPLATE_SIZE = 256
cfg.TEST.SEARCH_FACTOR = 2.0
cfg.TEST.SEARCH_SIZE = 128
cfg.TEST.EPOCH = 500
cfg.TEST.CHECKPOINT = None
cfg.TEST.WINDOW = False # window penalty
cfg.TEST.NUM_TEMPLATES = 1

cfg.TEST.UPDATE_INTERVALS = edict()
cfg.TEST.UPDATE_INTERVALS.DEFAULT = 999999
#
cfg.TEST.UPDATE_THRESHOLD = edict()
cfg.TEST.UPDATE_THRESHOLD.DEFAULT = 1.0
#
cfg.TEST.MULTI_MODAL_VISION = edict()
cfg.TEST.MULTI_MODAL_VISION.DEFAULT = True
#
cfg.TEST.MULTI_MODAL_LANGUAGE = edict()
cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
cfg.TEST.MULTI_MODAL_LANGUAGE.CMOTB = False
#
cfg.TEST.USE_NLP = edict()
cfg.TEST.USE_NLP.DEFAULT = False
cfg.TEST.USE_NLP.TNL2K = True
cfg.TEST.USE_NLP.CMOTB = False

cfg.TEST.TEMPLATE_POOL = edict()
cfg.TEST.TEMPLATE_POOL.ENABLE = False
cfg.TEST.TEMPLATE_POOL.SIZE = 8
cfg.TEST.TEMPLATE_POOL.MAX_AGE = 300
cfg.TEST.TEMPLATE_POOL.MAX_AGE_HARD = 0
cfg.TEST.TEMPLATE_POOL.W_SCORE = 1.0
cfg.TEST.TEMPLATE_POOL.W_AGE = 0.30
cfg.TEST.TEMPLATE_POOL.UPDATE_ON_STATE_CHANGE = False
cfg.TEST.TEMPLATE_POOL.UPDATE_ON_INTERVAL = True
cfg.TEST.TEMPLATE_POOL.STATE_STABLE_FRAMES = 1
cfg.TEST.TEMPLATE_POOL.STATE_SWITCH_COOLDOWN = 3
cfg.TEST.TEMPLATE_POOL.INITIALIZE_DYNAMIC_POOLS_WITH_STATIC = False
cfg.TEST.TEMPLATE_POOL.USE_VALID_WEIGHT_FOR_UPDATE = False
cfg.TEST.TEMPLATE_POOL.USE_STATE_CONFIDENCE_FOR_UPDATE = False
cfg.TEST.TEMPLATE_POOL.STATE_CONFIDENCE_THRESHOLD = 0.0
cfg.TEST.TEMPLATE_POOL.INVALID_PROB_THRESHOLD = 1.0
cfg.TEST.TEMPLATE_POOL.VISUAL_TEMPLATE_THRESHOLD = 0.0
cfg.TEST.TEMPLATE_POOL.DIVERSITY_SIMILARITY_THRESHOLD = 1.01
cfg.TEST.TEMPLATE_POOL.AGGREGATION = edict()
cfg.TEST.TEMPLATE_POOL.AGGREGATION.ENABLE = False
cfg.TEST.TEMPLATE_POOL.AGGREGATION.STATE_BIAS = 0.3
cfg.TEST.TEMPLATE_POOL.AGGREGATION.USE_STATE_PROB = False
cfg.TEST.TEMPLATE_POOL.AGGREGATION.MIN_DYNAMIC = 1


_DEFAULT_CFG = copy.deepcopy(cfg)


def reset_config():
    cfg.clear()
    cfg.update(copy.deepcopy(_DEFAULT_CFG))


def _edict2dict(dest_dict, src_edict):
    if isinstance(dest_dict, dict) and isinstance(src_edict, dict):
        for k, v in src_edict.items():
            if not isinstance(v, edict):
                dest_dict[k] = v
            else:
                dest_dict[k] = {}
                _edict2dict(dest_dict[k], v)
    else:
        return


def gen_config(config_file):
    cfg_dict = {}
    _edict2dict(cfg_dict, cfg)
    with open(config_file, 'w') as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)


def _update_config(base_cfg, exp_cfg):
    if isinstance(base_cfg, dict) and isinstance(exp_cfg, edict):
        for k, v in exp_cfg.items():
            if k in base_cfg:
                if not isinstance(v, dict):
                    base_cfg[k] = v
                else:
                    _update_config(base_cfg[k], v)
            else:
                raise ValueError("{} not exist in config.py".format(k))
    else:
        return


def _base_config_names(base_config):
    if base_config is None:
        return []
    if isinstance(base_config, str):
        return [base_config]
    if isinstance(base_config, (list, tuple)) and all(isinstance(name, str) for name in base_config):
        return list(base_config)
    raise TypeError("BASE must be a string or a list of strings")


def _load_config_into(target_cfg, filename, loading=None):
    filename = os.path.abspath(os.path.expanduser(filename))
    loading = set() if loading is None else loading
    if filename in loading:
        raise ValueError("Circular BASE config reference: {}".format(filename))

    loading.add(filename)
    with open(filename) as f:
        loaded = yaml.safe_load(f) or {}
    exp_config = edict(loaded)

    for base_config_name in _base_config_names(exp_config.pop("BASE", None)):
        base_file = base_config_name
        if not os.path.isabs(base_file):
            base_file = os.path.join(os.path.dirname(filename), base_file)
        _load_config_into(target_cfg, base_file, loading)

    _update_config(target_cfg, exp_config)
    loading.remove(filename)


def load_lwttrack_cfg_isolated(filename):
    """Load a config tree without mutating the process-global student config."""
    isolated_cfg = copy.deepcopy(_DEFAULT_CFG)
    _load_config_into(isolated_cfg, filename)
    return isolated_cfg


def update_config_from_file(filename, reset=True):
    if reset:
        reset_config()
    _load_config_into(cfg, filename)

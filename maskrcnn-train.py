import os
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator

########################################
# PATHS
########################################
DATASET_ROOT = "/home/sena/Desktop/bm/projeler/veri-madenciligi/datasets/maskrcnn-coco"

TRAIN_JSON = os.path.join(DATASET_ROOT, "train/_annotations2.json")
TRAIN_IMG  = os.path.join(DATASET_ROOT, "train")

VAL_JSON   = os.path.join(DATASET_ROOT, "valid/_annotations2.json")
VAL_IMG    = os.path.join(DATASET_ROOT, "valid")

########################################
# REGISTER DATASET
########################################
register_coco_instances("aircraft_train", {}, TRAIN_JSON, TRAIN_IMG)
register_coco_instances("aircraft_val", {}, VAL_JSON, VAL_IMG)

########################################
# CONFIG
########################################
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file(
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
))

cfg.DATASETS.TRAIN = ("aircraft_train",)
cfg.DATASETS.TEST  = ("aircraft_val",)

cfg.DATALOADER.NUM_WORKERS = 2

# Pretrained COCO weights
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
)

# Batch (YOLO batch=8 benzeri)
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.IMS_PER_BATCH = 8

MAX_ITER = 25000
cfg.SOLVER.MAX_ITER = MAX_ITER
cfg.SOLVER.STEPS = (15000, 20000)
cfg.SOLVER.GAMMA = 0.1
cfg.SOLVER.WARMUP_ITERS = 1000

cfg.MODEL.BACKBONE.FREEZE_AT = 2
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 64

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3  # airplane, drone, helicopter

cfg.INPUT.MIN_SIZE_TRAIN = (640,)
cfg.INPUT.MAX_SIZE_TRAIN = 640
cfg.INPUT.MIN_SIZE_TEST  = 640
cfg.INPUT.MAX_SIZE_TEST  = 640

cfg.OUTPUT_DIR = "./maskrcnn_result"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

########################################
# TRAINER
########################################
class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "eval")
        return COCOEvaluator(dataset_name, cfg, False, output_folder)

########################################
# TRAIN
########################################
trainer = Trainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()

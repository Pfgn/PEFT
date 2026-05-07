from yacs.config import CfgNode as CN

_C = CN()

_C.dataset = ""  # Dataset name
_C.root = ""  # Directory where datasets are stored
_C.imb_factor = None  # for long-tailed cifar dataset

_C.backbone = ""
_C.resolution = 224

_C.output_dir = None  # Directory to save the output files (like log.txt and model weights)
_C.print_freq = 10  # How often (batch) to print training information

_C.seed = None  # use manual seed
_C.deterministic = False  # output deterministic results
_C.gpu = None  # assign a single gpu 
_C.num_workers = 20
_C.prec = "fp16"  # fp16, fp32, amp

_C.num_epochs = 10
_C.batch_size = 128
_C.micro_batch_size = 128  # for gradient accumulation, must be a divisor of batch size
_C.lr = 0.01
_C.weight_decay = 5e-4
_C.momentum = 0.9
_C.loss_type = "LA"  # "CE" / "Focal" / "LDAM" / "CB" / "GRW" / "BS" / "LA" / "LADE"

_C.classifier = "CosineClassifier"
_C.scale = 25  # for cosine classifier

_C.full_tuning = False  # full fine-tuning
_C.bias_tuning = False  # only fine-tuning the bias 
_C.ln_tuning = False  # only fine-tuning the layer norm
_C.bn_tuning = False  # only fine-tuning the batch norm (only for resnet)
_C.vpt_shallow = False
_C.vpt_deep = False
_C.adapter = False
_C.adaptformer = False
_C.lora = False
_C.lora_mlp = False
_C.ssf_attn = False
_C.ssf_mlp = False
_C.ssf_ln = False
_C.mask = False   # fine-tuning a specific proportion of all parameters
_C.partial = None  # fine-tuning (or parameter-efficient fine-tuning) partial block layers
_C.freeze_layers = 0  # number of early transformer blocks to freeze (used by Aletheia and batch runner)
_C.vpt_len = None  # length of VPT sequence
_C.adapter_dim = None  # bottle dimension for adapter / adaptformer / lora.
_C.adaptformer_scale = "learnable"  # "learnable" or scalar
_C.mask_ratio = None
_C.mask_seed = None

_C.init_head = None  # "text_feat" (only for CLIP) / "class_mean" / "1_shot" / "10_shot" / "100_shot" / "linear_probe"
_C.prompt = "default" # "classname" / "default" / "ensemble" / "descriptor"
_C.tte = False  # test-time ensemble
_C.expand = 24 # expand the width and height of images for test-time ensemble
_C.tte_mode = "fivecrop" # "fivecrop" / "tencrop" / "randaug"
_C.randaug_times = 1

_C.zero_shot = False  # zero-shot CLIP (only for CLIP)
_C.test_only = False  # load model and test
_C.test_train = False  # load model and test on the training set
_C.model_dir = None

# QLoRA-style quantization for frozen backbone (currently ViT path).
_C.qlora = False
_C.qlora_bits = 4
_C.qlora_quant_type = "nf4"  # "nf4" or "fp4"
_C.qlora_double_quant = True
_C.qlora_compute_dtype = "fp16"  # "fp16" / "bf16" / "fp32"

# AdaLoRA specific configurations
_C.adalora = False
_C.adalora_init_r = 12
_C.adalora_target_r = 8
_C.adalora_alpha = 8
_C.adalora_dropout = 0.0
_C.adalora_tinit = 0
_C.adalora_tfinal = 0
_C.adalora_deltaT = 1
_C.adalora_beta1 = 0.85
_C.adalora_beta2 = 0.85
_C.adalora_orth_reg_weight = 0.5
# VBLoRA specific configurations
_C.vblora = False
_C.vblora_r = 4
_C.vblora_num_vectors = 256
_C.vblora_vector_length = 256
_C.vblora_topk = 2
_C.vblora_dropout = 0.0
_C.vblora_init_logits_std = 0.1
_C.vblora_init_vector_bank_bound = 0.02
# VeRA specific configurations
_C.vera = False
_C.vera_r = None
_C.vera_projection_seed = 0
_C.vera_d_initial = 0.1
_C.vera_save_projection = True
_C.vera_dropout = 0.0
# ABBA-Adapter specific configurations
_C.abba = False
_C.abba_r1 = 8
_C.abba_r2 = 8
_C.abba_alpha1 = 8
_C.abba_alpha2 = 8
_C.abba_dropout = 0.0
# FourierFT specific configurations
_C.fourierft = False
_C.fourierft_n_frequency = 1000
_C.fourierft_scaling = 150.0
_C.fourierft_random_loc_seed = 777
_C.fourierft_init_weights = False
# UniLoRA specific configurations
_C.unilora = False
_C.unilora_theta_d_length = 256
_C.unilora_proj_seed = 42
_C.unilora_init_bound = 0.02

# Aletheia-LoRA specific configurations
_C.aletheia = False
_C.aletheia_top_pct = 75
_C.aletheia_probe_batches = 5
_C.aletheia_chunk_size = 8
_C.aletheia_probe_only = False

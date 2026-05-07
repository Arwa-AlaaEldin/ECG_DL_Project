import os

MITBIH_PATH = r"D:\ITI resourses\Deep Learning\DL Project\mit-bih-arrhythmia-database-1.0.0"
PTB_PATH = r"D:\ITI resourses\Deep Learning\DL Project\ptb-diagnostic-ecg-database-1.0.0"
OUT_DIR = r"D:\ITI resourses\Deep Learning\ecg_dl_project\checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

input_size = 300        
sample_fs  = 125
window_sec = 10
window_len = window_sec * sample_fs
ARRHYTHMIA_classes = ['N', 'S', 'V', 'F', 'Q']
N_ARRHY= len(ARRHYTHMIA_classes)
MI_classes = ['Normal', 'MI']
N_MI = len(MI_classes)

MITBIH_RECORDS = [
    '100','101','102','103','104','105','106','107','108','109',
    '111','112','113','114','115','116','117','118','119','121',
    '122','123','124','200','201','202','203','205','207','208',
    '209','210','212','213','214','215','217','219','220','221',
    '222','223','228','230','231','232','233','234'
]

AAMI_MAP = {
    # Normal (N)
    'N':'N', 'L':'N', 'R':'N', 'e':'N', 'j':'N',
    # Supraventricular (S)
    'A':'S', 'a':'S', 'J':'S', 'S':'S',
    # Ventricular (V)
    'V':'V', 'E':'V',
    # Fusion (F)
    'F':'F',
    # Unknown/Paced (Q)
    '/':'Q', 'f':'Q', 'Q':'Q',
}

ABLATION_CONFIGS = {

    "baseline": {
        "n_res_blocks":  5,          
        "use_balancing": True,        
        "lr_step_per": "iter",     
        "lr_step_size": 10000,
        "lr_gamma": 0.75,
        "epochs": 50,
        "lr": 1e-3,
        "batch_size": 256 ,       
        "arrhy_ckpt":"arrhy_best.pt",
        "transfer_ckpt": "transfer_best.pt",
    },

    "fewer_blocks": {
        "n_res_blocks": 3,
        "use_balancing": True,
        "lr_step_per": "iter",
        "lr_step_size": 10000,
        "lr_gamma": 0.75,
        "epochs": 50,
        "lr": 1e-3,
        "batch_size": 128,
        "arrhy_ckpt":    "abl_fewer_blocks_arrhy.pt",
        "transfer_ckpt": "abl_fewer_blocks_transfer.pt",
    },

    "no_balancing": {
        "n_res_blocks": 5,
        "use_balancing": False,
        "lr_step_per": "iter",
        "lr_step_size": 10000,
        "lr_gamma":0.75, 
        "epochs": 50,
        "lr": 1e-3,
        "batch_size": 128,
        "arrhy_ckpt":"abl_no_balance_arrhy.pt",
        "transfer_ckpt": "abl_no_balance_transfer.pt",
    },

    "different_batch_size": {
        "n_res_blocks": 5,
        "use_balancing": True,
        "lr_step_per": "iter",     
        "lr_step_size":10000,        
        "lr_gamma": 0.75,
        "epochs":50,
        "lr": 1e-3,
        "batch_size": 128,
        "arrhy_ckpt":  "abl_epoch_lr_arrhy.pt",
        "transfer_ckpt": "abl_epoch_lr_transfer.pt",
    },
}

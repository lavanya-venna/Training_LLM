from pathlib import Path

def get_config():
    return {
        "batch_size": 8, 
        "num_epochs": 20,
        "lr": 10 ** -4,
        "seq-len": 350, 
        "d_model": 512,
        "lang-src": "en", 
        "lang-tgt": "it",
        "model-folder": "weights",
        "model-basename": "tmodel_",
        "preload": None,
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel" 
    }

def get_weigts_file_path(config, _epoch: str):
    model_folder = config['model-folder']
    model_basename = config['model-basename']
    model_filename = f"{model_basename}{_epoch}.pt"
    #Change the path according to where you want the model checkpoints to be located
    return str(Path('/home/lavanya.venna/training_models')/model_folder/model_filename)

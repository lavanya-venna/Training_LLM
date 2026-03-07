import torch
import torch.nn as nn
import torch.version
from torch.utils.data import Dataset, random_split, DataLoader

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from pathlib import Path
from utils.dataset import BilingualData, causal_mask
from driver import build_transformer
# from torch.utils.tensorboard.writer import SummaryWriter
from config import get_config, get_weigts_file_path
from tqdm import tqdm
import torchmetrics
import logging
import wandb

def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    #Precompute the encoder output and reuse it for every token we get from the decoder
    encoder_output = model.encode(source, source_mask)

    #Initialize the decoder input
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        #Build mask for the target 
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source).to(device)

        #Calculate the output of the decoder
        decoder_output = model.decode(decoder_input, source_mask, decoder_mask, encoder_output)

        #Get the next token by projecting the last token of the decoder output - (batch_size, seq_len, d_model) => (batch_size, d_model)
        prob = model.project(decoder_output[:, -1])

        #Select the token with the max prob
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat([decoder_input, torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0) #To remove the batch_size 

def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, epoch, writer=None, num_examples = 2, is_val= False):
    model.eval() #Tell pytorch we are going to evaluate the model
    count = 0

    source_texts = []
    expected = []
    predicted = []

    #Size of control window 
    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            #Verify if batch size is 1
            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy()) # type: ignore

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            #Print to the console
            if not is_val:
                print_msg('-'*console_width)
                print_msg(f"SOURCE: {source_text}")
                print_msg(f"TARGET: {target_text}")
                print_msg(f"PREDICTED: {model_out_text}")

            if not is_val and count == num_examples:
                break

        if writer:

            #Evaluating char level
            metric = torchmetrics.CharErrorRate()
            cer = metric(predicted, expected)
            wandb.log({"val_char_error_rate":cer, "global_step":epoch})
            # writer.add_scalar('validation cer', cer, global_state)
            # writer.flush()

            #Evaluating Word level
            metric = torchmetrics.WordErrorRate()
            wer = metric(predicted, expected)
            # writer.add_scalar('Validation wer', wer, global_state)
            # writer.flush()
            wandb.log({"val_word_error_rate":wer, "global_step":epoch})

            #Evaluating using BLEU
            metric = torchmetrics.BLEUScore()
            ber = metric(predicted, expected)
            # writer.add_scalar('Validation BLUE', ber, global_state)
            # writer.flush()
            wandb.log({"val_blue_score":ber, "global_step":epoch})

def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token = "[UNK]")) # type: ignore
        tokenizer.pre_tokenizer = Whitespace() # type: ignore
        trainer = WordLevelTrainer(special_tokens=['[UNK]', '[PAD]', '[SOS]', '[EOS]'], min_frequency = 2) # type: ignore
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def get_ds(config:dict) -> tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:

    """
    Load the dataset and return train/validation data as dataloaders along with tokenizers for the source and target language.

    args:
        config: configuration file 

    return:
        training_dataloader: DataLoader
        validation_dataloader: DataLoader
        source_tokenizer: Tokenizer for the source language
        target_tokenizer: Tokenizer for the target language
    """

    ds_raw = load_dataset('opus_books', f"{config['lang-src']}-{config['lang-tgt']}", split = 'train')

    #Build tokenizers
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang-src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang-tgt'])

    #Spliting the data into train and validation tokens
    train_ds_size = int(0.9 * len(ds_raw)) # type: ignore
    val_ds_size = len(ds_raw) - train_ds_size # type: ignore

    #Randomly splitting data into train and val dataset
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size]) # type: ignore

    #Create the Dataset
    train_ds = BilingualData(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang-src'], config['lang-tgt'], config['seq-len'])
    val_ds = BilingualData(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang-src'], config['lang-tgt'], config['seq-len'])

    # data_dict = train_ds[0]
    # print(f"The encoder mask is: {data_dict['encoder_mask'].size()}\n")
    # print(f"The decoder mask is: {data_dict['decoder_mask'].size()}\n")

    #Max seq lengths for src and tgt data should have come earlier but after experiment we have mentioned the seq-len in config file
    max_seq_len_src = 0
    max_seq_len_tgt = 0

    for item in ds_raw:
        item_src = len(tokenizer_src.encode(item['translation'][config['lang-src']]).ids) # type: ignore
        item_tgt = len(tokenizer_tgt.encode(item['translation'][config['lang-tgt']]).ids) # type: ignore
        max_seq_len_src = max(max_seq_len_src, item_src)
        max_seq_len_tgt = max(max_seq_len_tgt, item_tgt)

    print(f"The max sequence length for src language is: {max_seq_len_src}")
    print(f"The max sequence length for target language is: {max_seq_len_tgt}")

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

def get_model(config, vocab_src_lang, vocab_tgt_lang):
    model = build_transformer(vocab_src_lang, vocab_tgt_lang, config['seq-len'], config['seq-len'], config['d_model'])
    return model

def train_model(config:dict) -> None:

    log = logging.getLogger("basic-llm-training")
    logging.basicConfig(
        filename='training_info.log',
        filemode='a',
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )

    #Define the device
    logging.info(f"The availablility of cuda gup is:{torch.cuda.is_available()} and it's version is {torch.version.cuda}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'gpu')
    
    logging.info(f"The device in use is: {device}")
    
    #Making sure to create the path to save the model
    Path(config['model-folder']).mkdir(parents=True, exist_ok=True)

    #Get the data
    train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer = get_ds(config)
    logging.info(f"Collected the training dataloader, validation dataloader along with the source tokenizer and the target tokenizer!")

    #Get model
    model = get_model(config, src_tokenizer.get_vocab_size(), tgt_tokenizer.get_vocab_size()).to(device)
    logging.info(f"Model loaded to {device}!")

    #TensorBoard
    # writer = SummaryWriter(config['experiment_name'])

    #wandb initialization
    wandb.init(
        entity="lavanya-venna-tih",
        project="transformer-translation",
        config={
            "learning_rate":config['lr'],
            "architecture":"Transformer",
            "dataset": "opus_books",
            "epochs": config['num_epochs'] 
        }
    )

    #Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr = config['lr'], eps=1e-9)

    initail_epoch = 0
    global_step = 0

    #Load the model
    if config['preload']:
        model_filename = Path(get_weigts_file_path(config, config['preload']))
        model_filename.mkdir(parents=True, exist_ok=True) #parents=True argument tells the mkdir() method to create any intermediate parent directories that do not already exist
        logging.info(f"Loading pretrained model from {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer-state-dict'])
        global_step = state['global-step']

    # Lable smoothing is used to lower the confidence and ignore_index is used to ignore the PADed tokens
    loss_fn = nn.CrossEntropyLoss(ignore_index=src_tokenizer.token_to_id('[PAD]'), label_smoothing=0.1).to(device)

    #Training loop
    for epoch in range(initail_epoch, config['num_epochs']):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}") # type: ignore

        for batch in batch_iterator:

            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            # print(f"The shape of the input to the encode method is: {encoder_input.shape}")

            #Encode the input using the encoder of the model
            encoded_output = model.encode(encoder_input, encoder_mask)

            #Decode the encoded value
            decoded_output = model.decode(decoder_input, encoder_mask, decoder_mask, encoded_output)

            #Projection to target vocabulary
            projection = model.project(decoded_output)

            #Use the label to calculate the loss
            label = batch['label'].to(device)

            #Calculate the loss 
            loss = loss_fn(projection.view(-1, tgt_tokenizer.get_vocab_size()), label.view(-1))

            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})

            #Log the loss
            # writer.add_scalar('train = loss', loss.item(), global_step)
            # writer.flush()

            wandb.log({"train_loss": loss.item()})

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            # run_validation(model, val_dataloader, src_tokenizer, tgt_tokenizer, config['seq-len'], device, lambda msg: batch_iterator.write(msg), global_step, writer)

            global_step += 1

        #Validation loop to check how the model is evolving while training
        run_validation(model, val_dataloader, src_tokenizer, tgt_tokenizer, config['seq-len'], device, lambda msg: batch_iterator.write(msg), epoch, is_val=True)
        torch.cuda.empty_cache()

        # Save the model at the end of every epoch
        model_filename = Path(get_weigts_file_path(config, f'{epoch:02d}'))
        model_filename.mkdir(parents=True, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict,
            'global_step': global_step
        }, model_filename)

if __name__ == '__main__':
    config = get_config()
    train_model(config)


    





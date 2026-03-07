import torch 
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualData(Dataset):

    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

        #Initialise start of token, end of token and pading
        self.sos_token = torch.tensor([tokenizer_src.token_to_id("[SOS]")], dtype = torch.int64)
        self.eos_token = torch.tensor([tokenizer_src.token_to_id("[EOS]")], dtype = torch.int64)
        self.pad_token = torch.tensor([tokenizer_src.token_to_id("[PAD]")], dtype = torch.int64)

    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, index):
        # We will extract original pair from huggingface dataset
        src_target_pair = self.ds[index]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        #convert text to token then into input ids
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        #pad tokens to input length to get sequence length
        #so we calculate how many paddings are required
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sentence is too long")
        
        #Let's buld tensors for input of encoder, output from decoder and target
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens, dtype=torch.int64), 
            self.eos_token,
            torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64)
        ]) #encoder_input of dimension (seq_len, )

        decoder_input = torch.cat([
            self.sos_token, 
            torch.tensor(dec_input_tokens, dtype = torch.int64),
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype= torch.int64)
        ]) #decoder_input of dimension (seq_len, )

        label = torch.cat([
            torch.tensor(dec_input_tokens, dtype=torch.int64), 
            self.eos_token,
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64)
        ]) #label of dimension (seq_len, )

        # Check if encoder_input and decoder_input are same length as seq_len
        assert encoder_input.size(0) == self.seq_len #.size(0) is the same as .shape[0]
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input, 
            "encoder_mask": (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), #this gives a tensor of dimension (1, 1, seq_len) where the inputs of non_pads are 1 and the other's are 0
            "decoder_mask": (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)), # broadcasting to (1, seq_len, seq_len) then & to causal mask
            # padding mask & causal mask --> 1 and 1 gives 1 others is 0 
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text
        }
    
def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int) #you get a (1, seq_len, seq_len) is 1 with upper matrix rest is diagnol and lower triangle
    return mask == 0 # Mask == 0, gives the other way round making lower matrix are 1 and the upper matrix is 0

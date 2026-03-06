import torch
import torch.nn as nn
import math


# Module for Word embeddings
class WordEmbeddings(nn.Module):

    def __init__(self, d_model, seq_length):
        super().__init__()
        self.seq_length = seq_length
        self.d_model = d_model
        self.embedding = nn.Embedding(seq_length, d_model)

    def forward(self, X):
        # temp = list(self.embedding.parameters())
        # print(f"Let's check the parameters of the self.embedding module where in the size of the parameter should be vocabsize x 512. \n So, let's check it out\n {temp[0].shape}\n\n")
        # Y = self.embedding(X)
        # print(f"The shape of the result of X after embedding is: {Y.shape}\n\n")
        # Ydash = Y * math.sqrt(self.d_model)
        # print(f"The shape of the result after math.sqrt is: {Ydash.shape}\n\n")
        return self.embedding(X) * math.sqrt(self.d_model)
    
# Module for positional encoding
class PostionalEncoding(nn.Module):

    def __init__(self, d_model, seq_len, dropout):
        super().__init__()
        self.seq_length = seq_len
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        # print(f"The seq_len is {self.seq_length} and the d_model is: {self.d_model}")

        # Create a matrix with zeros to store the positional encodings. 
        # The positional encodings should be of dimensions (seq_length, d_model) similar to the word embeddings. As they are added together later on.
        pe = torch.zeros(self.seq_length, self.d_model)

        # Implement the formula where position tensor is the numerator and the div_term is the denominator. Both of these are used in the sin and cos formula to calculate the pe
        position = torch.arange(0, self.seq_length, dtype=torch.float).unsqueeze(1)
        div_tem = torch.exp(-math.log(10000) * torch.arange(0, d_model, 2).float() / d_model)

        #Let's use the sin formula for even terms pe[0::2] for even
        pe[:, 0::2] = torch.sin(position * div_tem)

        #Let's use the cos formula for odd dimensions pe[1::2] 
        pe[:, 1::2] = torch.cos(position * div_tem)

        #Now we have the positional encoding, let's unsqueeze it to accomodate the batch size as well
        pe = pe.unsqueeze(0)

        # Register pe in the buffer of the Module
        self.register_buffer("pe", pe)
        self.pe: torch.Tensor

    def forward(self, X):

        # Add the positional encoding to the word embeddings, here the requires_grad can be added or not added as it pe is a buffer tensor, it is non trainable implicitely
        X = X + (self.pe[:, :X.shape[1], :]).requires_grad_(False)

        #Return the dropout
        return self.dropout(X)

# Module for layer Normalization
class LayerNormalization(nn.Module):
    
    def __init__(self, features, epsilon = 10**-6):
        super().__init__()
        self.features = features
        self.ep = epsilon
        self.alpha = nn.Parameter(torch.ones(features)) #Multiplied
        self.beta = nn.Parameter(torch.zeros(features)) #Added

    def forward(self, X):
        # Calculate the mean
        self.mean = X.mean(dim = -1, keepdim = True)
        self.std = X.std(dim = -1, keepdim = True)
        # return (self.alpha * (X - self.mean) / math.sqrt(math.pow(self.std, 2))) + self.ep + self.beta
        return self.alpha * (X - self.mean) / (self.std + self.ep) + self.beta

# Module for feed forward layer
class FeedForwardBlock(nn.Module):

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, X):
        return self.linear2(self.dropout(torch.relu(self.linear1(X))))

# Module for Residual connection
class ResidualConnection(nn.Module):

    def __init__(self, features, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, X, sublayer):
        return X + self.dropout(sublayer(self.norm(X)))

class MultiheadAttention(nn.Module):

    def __init__(self, d_model, h, dropout):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.dropout = nn.Dropout(dropout)

        #Before we assign d_k as d_model / h, let us check if d_model is divisible by h so that it can be divided equally
        assert self.d_model % self.h == 0, "d_model is not divisible by h"

        #Initialize d_k as d_model // h
        self.d_k = self.d_model // self.h

        #Now, let's initialize linear layers to get query, key and value tensors
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    @staticmethod
    def multiheadscores(query, key, value, mask, dropout):

        d_k = query.shape[-1]

        #Let's now calculate the dot product of query and key tensors
        attention_scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)

        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
            # print("Let's live this to decoder part")

        attention_scores = attention_scores.softmax(dim = -1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores
        

    def forward(self, q, k, v, mask):

        #Use the linear layers to get query, key and value vectors
        self.query = self.w_q(q)
        self.key = self.w_k(k)
        self.value = self.w_v(v)

        #Now that we have query, key and value tensors, let's move on to splitting them up into -> (batch_size, seq_lenght, h, d_k) where h is the number of heads and d_k is the d_model // number of heads
        #After that we need to convert query, key and value tensors from (batch_size, seq_length, h, d_k) to (batch_size, h, seq_length, d_k) as we want to calculate multiheads with sequence length and d_k
        # print(f"The shape of the input(k) is: {self.key.shape} when the shape of q is: {self.query.shape}")
        self.query = self.query.view(self.query.shape[0], self.query.shape[1], self.h, self.d_k).transpose(1, 2)
        self.key = self.key.view(self.key.shape[0], self.key.shape[1], self.h, self.d_k).transpose(1, 2)
        self.value = self.value.view(self.value.shape[0], self.value.shape[1], self.h, self.d_k).transpose(1, 2)

        #Now, that we have query, key and value tensors, let's calculate the multihead attention scores and the attention values using a static method called multihead
        x, attention_scores = MultiheadAttention.multiheadscores(self.query, self.key, self.value, mask=mask, dropout=self.dropout)

        #Now, we need to convert x back to (batch_size, seq_length, h, d_k) so that we can convert it back to (batch_size, seq_length, h*d_k) where h*d_k = d_model
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        return self.w_o(x)

#Module that combines all the sublayers into an encoder block
class EncoderBlock(nn.Module):

    def __init__(self, features, self_attention_mask: MultiheadAttention, feed_forward_block: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attention_mask = self_attention_mask
        self.feed_forward_block = feed_forward_block
        self.dropout = nn.Dropout(dropout)
        self.residual_connections = nn.ModuleList(ResidualConnection(features, dropout) for _ in range(2))

    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_mask(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x

# Defining the encoder module. This can run 'n' times as each encoder can be stacked on top of each other
# The output of one encoder is given the the next in the stack
# The final encoder output is given to the decoder
class Encoder(nn.Module):

    # We use layers which takes in an object of class nn.ModuleList. The ModuleList will have multiple encoders - [EncoderBlock for _ in range(n)]
    def __init__(self, features: int, layers: nn.ModuleList):
        super().__init__()
        self.features = features
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        # Each layer in the self.layers is an encoder block
        # The encoder block takes the x and mask and gives an output x
        # That output is resent to the encoder block 
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

# Build the decoder block similar to encoder block
# We use the same multiheadattention block for self attention and cross attention in decoder
class DecoderBlock(nn.Module):

    def __init__(self, features, self_attention_block: MultiheadAttention, cross_attention_block: MultiheadAttention, feed_forward_block: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.features = features
        # The number of residual connections here are 3 in decoder
        self.residual_connection_blocks = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

    # The forward method takes the input x, the encoder input encoder_block
    def forward(self, x, src_mask, target_mask, encoder_block):
        x = self.residual_connection_blocks[0](x, lambda x: self.self_attention_block(x, x, x, target_mask))
        x = self.residual_connection_blocks[1](x, lambda x: self.cross_attention_block(x, encoder_block, encoder_block, src_mask))
        x = self.residual_connection_blocks[2](x, self.feed_forward_block)
        return x
    
class Decoder(nn.Module):

    def __init__(self, features, layers: nn.ModuleList):
        super().__init__()
        self.norm = LayerNormalization(features)
        self.layers = layers

    # Give the same inputs you give to the forward block of decoderblock class
    def forward(self, x, src_mask, target_mask, encoder_block):
        for layer in self.layers:
            x = layer(x, src_mask, target_mask, encoder_block)

        return self.norm(x)
    
# Linear Layer that projects the d_model into vocab size. Hence, the final linear layer is called the projection layer
class Projection(nn.Module):

    def __init__(self, d_model, d_l):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = d_l
        self.linear_layer = nn.Linear(d_model, d_l)

    def forward(self, x):
        return torch.log_softmax(self.linear_layer(x), dim=-1)

class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder, src_emb: WordEmbeddings, tgt_emb: WordEmbeddings, src_pos: PostionalEncoding, tgt_pos: PostionalEncoding, projection: Projection):
        super().__init__()
        self.src_emb = src_emb
        self.tgt_emb = tgt_emb
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.encoder = encoder
        self.decoder = decoder
        self.projection = projection

    def encode(self, src, src_mask):
        src = self.src_emb(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, tgt, src_mask, target_mask, encoder_block):
        tgt = self.tgt_emb(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, src_mask, target_mask, encoder_block)
        
    def project(self, x):
        return self.projection(x)
    
#Building the transformer with all the hyperparameters and combining all building blocks
def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int, tgt_seq_len: int, d_model: int = 512, n: int = 6, h: int = 8, dropout: float = 0.1, d_ff: int = 2048):

    #Create word embeddings
    src_emb = WordEmbeddings(d_model, src_vocab_size)
    tgt_emb = WordEmbeddings(d_model, tgt_vocab_size)

    # print(f"Successfully created the word embeddings for src_vocab and tgt_vocab of shape!")
    # print(f"The parameters and their shapes are {src_emb.parameters()}")

    #Create positional encodings to the word embeddings
    src_pos = PostionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PostionalEncoding(d_model, tgt_seq_len, dropout)

    # print(f"Successfully created positional encodings of shape {src_pos.shape} for source positional encoding and {tgt_pos.shape} for target positional encoding")

    #Create encoders and store them as encoder blocks (nn.Modules)
    encoder_blocks = []
    for _ in range(n):
        self_attention_block = MultiheadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff,dropout)
        encoder_block = EncoderBlock(d_model, self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))

    decoder_blocks = []
    for _ in range(n):
        self_attention_block = MultiheadAttention(d_model, h, dropout)
        cross_attention_block = MultiheadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(d_model, self_attention_block, cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    projection_layer = Projection(d_model, tgt_vocab_size)

    #Initialise the transformer block
    transformer = Transformer(encoder, decoder, src_emb, tgt_emb, src_pos, tgt_pos, projection_layer)

    #Initialise the weights of a transformer 
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer


if __name__ == "__main__":
    pass

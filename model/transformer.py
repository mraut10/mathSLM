import torch
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module): 
    def __init__(self,n_embds,head_size,dropout):
        super().__init__()
        self.head_size=head_size
        self.key=nn.Linear(n_embds,head_size,bias=False)
        self.query=nn.Linear(n_embds,head_size,bias=False)
        self.value=nn.Linear(n_embds,head_size,bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        B,C,E=x.shape
        tril = torch.tril(torch.ones(C, C, device=x.device))
        key=self.key(x)
        query=self.query(x)
        wei=query@key.transpose(-1,-2)*self.head_size**(-0.5)
        wei=wei.masked_fill(tril[:C,:C]==0,float('-inf'))
        wei=F.softmax(wei,dim=-1)
        wei = self.dropout(wei)
        v=self.value(x)
        out=wei@v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self,n_embd,n_heads,head_size,dropout):
        super().__init__()
        self.heads=nn.ModuleList([Head(n_embd,head_size,dropout) for i in range(n_heads)])
        self.proj=nn.Linear(n_embd,n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        out=torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.proj(out)
        out = self.dropout(out)
        return out

class FeedForward(nn.Module):
    def __init__(self,n_embd,dropout):
        super().__init__()
        self.process=nn.Sequential(nn.Linear(n_embd,4*n_embd,),nn.GELU(),nn.Linear(4*n_embd,n_embd),nn.Dropout(dropout))

    def forward(self,x):
        return self.process(x)

class Block(nn.Module):
    def __init__(self,n_embd,n_head,dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.head_size=n_embd//n_head
        self.attention=MultiHeadAttention(n_embd,n_head,self.head_size,dropout)
        self.feed_forward=FeedForward(n_embd,dropout)
        self.layer_norm1=nn.LayerNorm(n_embd)
        self.layer_norm2=nn.LayerNorm(n_embd)

    def forward(self,x):
        x=x+self.attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x
class GPT(nn.Module):
    def __init__(self,vocab_size,n_embd,n_head,context_length,n_layer,dropout):
        super().__init__()
        self.context_length = context_length
        self.token_embedding_table=nn.Embedding(vocab_size,n_embd)
        self.position_embedding_table=nn.Embedding(self.context_length,n_embd)
        self.blocks=nn.Sequential(*[Block(n_embd,n_head,dropout) for _ in range(n_layer)])
        self.layer_norm = nn.LayerNorm(n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)

    def forward(self,input,targets=None):
        B,C=input.shape
        token_emb=self.token_embedding_table(input)
        pos_emb=self.position_embedding_table(torch.arange(C,device=input.device))
        x=token_emb+pos_emb
        x=self.blocks(x)
        x=self.layer_norm(x)
        logits=self.lm_head(x)
        B,C,E=logits.shape
        logits=logits.view(B*C,E)
        if targets is None:
            loss=None
        else:
            targets=targets.view(B*C)
            loss=F.cross_entropy(logits,targets)

        return logits,loss
    
    @torch.no_grad()
    def generate(self,input,max_new_tokens):
        # input is of shape B,C here, the current context length 
        self.eval()
        for i in range(max_new_tokens):
            logits,loss=self.forward(input[:, -self.context_length:])
            probs=F.softmax(logits[-1,: ],dim=-1)
            next=torch.multinomial(probs,num_samples=1)
            input=torch.cat((input,next.view(1,1)),dim=1)
        self.train() 
        return input


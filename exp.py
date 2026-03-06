import torch


def cuasal_mask(size_of_tensor):

    #decoder_input
    decoder_input = torch.cat([
        torch.ones(2,3),
        torch.full((1,3), 2)
    ], dim=0)

    #padding token
    pad_token = torch.tensor([2])

    mask = torch.triu(torch.ones(1, size_of_tensor, size_of_tensor), diagonal=1).int()
    
    # print(f"The mask is: {mask}")

    mask = (mask == 0)

    temp = (decoder_input != pad_token).unsqueeze(0).unsqueeze(0).int() & mask
    print(f"The value of temp is: {temp}")

if __name__ == "__main__":
    cuasal_mask(3)
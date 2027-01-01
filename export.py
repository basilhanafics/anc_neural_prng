"""export trained Alice / GAN generator weights to flat float32 files for the C streamer"""
import torch, numpy as np, sys, anc, gan
def export_anc(variant, seed, path):
    A, _, _ = anc.load(variant, seed); sd = A.state_dict()
    order = ['f.weight','f.bias','c.0.weight','c.0.bias','c.2.weight','c.2.bias','c.4.weight','c.4.bias','c.6.weight','c.6.bias']
    np.concatenate([sd[k].numpy().ravel() for k in order]).astype(np.float32).tofile(path)
def export_gan(seed, path):
    sd = gan.load(seed).state_dict()
    order = ['m.0.weight','m.0.bias','m.2.weight','m.2.bias','m.4.weight','m.4.bias','m.6.weight','m.6.bias']
    np.concatenate([sd[k].numpy().ravel() for k in order]).astype(np.float32).tofile(path)
def key_hex(key_seed):
    g = torch.Generator().manual_seed(key_seed); k = torch.randint(0, 2, (64,), generator=g)
    return ''.join(str(int(b)) for b in k)
if __name__ == '__main__':
    kind = sys.argv[1]
    if kind == 'gan': export_gan(int(sys.argv[2]), sys.argv[3])
    else: export_anc(kind, int(sys.argv[2]), sys.argv[3])

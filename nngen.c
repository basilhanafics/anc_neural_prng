/* Counter-mode streamer for the trained neural generators (bit-exact up to float rounding at sign boundaries).
   usage: nngen {anc|gan} weights.bin KEYBITS(64 chars of 0/1) START_COUNTER [NBLOCKS]   -> raw bytes on stdout */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define B 512
static float W[200000];
static inline float sg(float x){ return 1.f/(1.f+expf(-x)); }
int main(int argc, char **argv){
  int gan = !strcmp(argv[1], "gan");
  FILE *f = fopen(argv[2], "rb"); size_t nw = fread(W, 4, 200000, f); fclose(f);
  float key[64]; for (int i = 0; i < 64; i++) key[i] = argv[3][i] == '1' ? 1.f : -1.f;
  uint64_t ctr = strtoull(argv[4], 0, 10); long long nblk = argc > 5 ? atoll(argv[5]) : -1;
  static float in[B][128], h[B][128], c1[B][2][129], c2[B][4][64], c3[B][4][64], g1[B][128], g2[B][128];
  static unsigned char out[B*8];
  for (int b = 0; b < B; b++) for (int i = 0; i < 64; i++) in[b][64+i] = key[i];
  while (nblk != 0){
    int nb = (nblk < 0 || nblk >= B) ? B : (int)nblk;
    for (int b = 0; b < nb; b++){ uint64_t v = ctr + b; for (int i = 0; i < 64; i++) in[b][i] = ((v >> (63-i)) & 1) ? 1.f : -1.f; }
    memset(out, 0, sizeof(out));
    if (!gan){
      float *fw = W, *fb = fw+128*128, *w0 = fb+128, *b0 = w0+2*4, *w2 = b0+2, *b2 = w2+4*2*2, *w4 = b2+4, *b4 = w4+16, *w6 = b4+4, *b6 = w6+4;
      for (int b = 0; b < nb; b++){
        for (int o = 0; o < 128; o++){ float s = fb[o]; const float *wr = fw + o*128; for (int i = 0; i < 128; i++) s += wr[i]*in[b][i]; h[b][o] = s; }
        for (int o = 0; o < 128; o++) h[b][o] = sg(h[b][o]);
        for (int oc = 0; oc < 2; oc++) for (int t = 0; t < 129; t++){ float s = b0[oc];
          for (int j = 0; j < 4; j++){ int p = t + j - 2; if (p >= 0 && p < 128) s += w0[oc*4+j]*h[b][p]; } c1[b][oc][t] = sg(s); }
        for (int oc = 0; oc < 4; oc++) for (int t = 0; t < 64; t++){ float s = b2[oc];
          for (int ic = 0; ic < 2; ic++) for (int j = 0; j < 2; j++) s += w2[(oc*2+ic)*2+j]*c1[b][ic][2*t+j]; c2[b][oc][t] = sg(s); }
        for (int oc = 0; oc < 4; oc++) for (int t = 0; t < 64; t++){ float s = b4[oc]; for (int ic = 0; ic < 4; ic++) s += w4[oc*4+ic]*c2[b][ic][t]; c3[b][oc][t] = sg(s); }
        for (int t = 0; t < 64; t++){ float s = b6[0]; for (int ic = 0; ic < 4; ic++) s += w6[ic]*c3[b][ic][t]; if (s > 0) out[b*8 + t/8] |= 128 >> (t%8); }
      }
    } else {
      float *w0 = W, *b0 = w0+128*128, *w2 = b0+128, *b2 = w2+128*128, *w4 = b2+128, *b4 = w4+128*128, *w6 = b4+128, *b6 = w6+64*128;
      for (int b = 0; b < nb; b++){
        for (int o = 0; o < 128; o++){ float s = b0[o]; for (int i = 0; i < 128; i++) s += w0[o*128+i]*in[b][i]; g1[b][o] = s > 0 ? s : 0.01f*s; }
        for (int o = 0; o < 128; o++){ float s = b2[o]; for (int i = 0; i < 128; i++) s += w2[o*128+i]*g1[b][i]; g2[b][o] = s > 0 ? s : 0.01f*s; }
        for (int o = 0; o < 128; o++){ float s = b4[o]; for (int i = 0; i < 128; i++) s += w4[o*128+i]*g2[b][i]; g1[b][o] = s > 0 ? s : 0.01f*s; }
        for (int t = 0; t < 64; t++){ float s = b6[t]; for (int i = 0; i < 128; i++) s += w6[t*128+i]*g1[b][i]; if (s > 0) out[b*8 + t/8] |= 128 >> (t%8); }
      }
    }
    if (fwrite(out, 1, nb*8, stdout) != (size_t)nb*8) return 0;
    ctr += nb; if (nblk > 0) nblk -= nb;
  }
  return 0;
}

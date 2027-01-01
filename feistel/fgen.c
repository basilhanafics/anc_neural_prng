/* ANC-Feistel streamer. usage: fgen weights.bin subkeys.bin ROUNDS ROT START_CTR [NCTR]  -> 16 bytes per counter on stdout
   weights.bin: Alice (mix-and-transform net) as written by export.py; subkeys.bin: ROUNDS*64 float32 (+-1).
   Same algorithm as feistel/fe.py (float rounding may differ from torch at exact sign boundaries). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static float W[40000], SK[128*64];
static inline float sg(float x){ return 1.f/(1.f+expf(-x)); }
static void alice(const float *in, float *f){   /* in[128] -> f[64] in {-1,+1} */
  const float *fw = W, *fb = fw+128*128, *w0 = fb+128, *b0 = w0+2*4, *w2 = b0+2, *b2 = w2+4*2*2, *w4 = b2+4, *b4 = w4+16, *w6 = b4+4, *b6 = w6+4;
  float h[128], c1[2][129], c2[4][64], c3[4][64];
  for (int o = 0; o < 128; o++){ float s = fb[o]; const float *wr = fw + o*128; for (int i = 0; i < 128; i++) s += wr[i]*in[i]; h[o] = sg(s); }
  for (int oc = 0; oc < 2; oc++) for (int t = 0; t < 129; t++){ float s = b0[oc];
    for (int j = 0; j < 4; j++){ int p = t + j - 2; if (p >= 0 && p < 128) s += w0[oc*4+j]*h[p]; } c1[oc][t] = sg(s); }
  for (int oc = 0; oc < 4; oc++) for (int t = 0; t < 64; t++){ float s = b2[oc];
    for (int ic = 0; ic < 2; ic++) for (int j = 0; j < 2; j++) s += w2[(oc*2+ic)*2+j]*c1[ic][2*t+j]; c2[oc][t] = sg(s); }
  for (int oc = 0; oc < 4; oc++) for (int t = 0; t < 64; t++){ float s = b4[oc]; for (int ic = 0; ic < 4; ic++) s += w4[oc*4+ic]*c2[ic][t]; c3[oc][t] = sg(s); }
  for (int t = 0; t < 64; t++){ float s = b6[0]; for (int ic = 0; ic < 4; ic++) s += w6[ic]*c3[ic][t]; f[t] = s > 0 ? 1.f : -1.f; }
}
int main(int argc, char **argv){
  FILE *fp = fopen(argv[1], "rb"); fread(W, 4, 40000, fp); fclose(fp);
  int r = atoi(argv[3]), rot = atoi(argv[4]); fp = fopen(argv[2], "rb"); fread(SK, 4, r*64, fp); fclose(fp);
  uint64_t ctr = strtoull(argv[5], 0, 10); long long n = argc > 6 ? atoll(argv[6]) : -1;
  static unsigned char out[4096*16]; float L[64], R[64], in[128], f[64], t[64];
  while (n != 0){
    int nb = (n < 0 || n >= 4096) ? 4096 : (int)n; memset(out, 0, nb*16);
    for (int b = 0; b < nb; b++){
      uint64_t v = ctr + b; for (int i = 0; i < 64; i++){ L[i] = ((v >> (63-i)) & 1) ? 1.f : -1.f; R[i] = 1.f; }
      for (int k = 0; k < r; k++){
        memcpy(in, R, 256); memcpy(in+64, SK+k*64, 256); alice(in, f);
        for (int i = 0; i < 64; i++) t[i] = L[i]*f[i];
        memcpy(L, R, 256); for (int i = 0; i < 64; i++) R[(i+rot)&63] = t[i];
      }
      for (int i = 0; i < 64; i++){ if (L[i] > 0) out[b*16 + i/8] |= 128 >> (i%8); if (R[i] > 0) out[b*16 + 8 + i/8] |= 128 >> (i%8); }
    }
    if (fwrite(out, 1, nb*16, stdout) != (size_t)nb*16) return 0;
    ctr += nb; if (n > 0) n -= nb;
  }
  return 0;
}

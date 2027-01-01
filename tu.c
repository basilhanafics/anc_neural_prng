/* TestU01 harness: reads raw bytes from stdin as big-endian 32-bit words.
   usage: tu {small|rabbit|alphabit} [nbits] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "unif01.h"
#include "bbattery.h"
static unsigned char buf[1<<20]; static size_t pos = sizeof(buf), len = sizeof(buf); static unsigned long long calls = 0;
static unsigned int next32(void){
  if (pos + 4 > len){ len = fread(buf,1,sizeof(buf),stdin); pos = 0; if (len < 4){ fprintf(stderr,"stream ended\n"); exit(2);} }
  unsigned int w = ((unsigned)buf[pos]<<24)|((unsigned)buf[pos+1]<<16)|((unsigned)buf[pos+2]<<8)|buf[pos+3]; pos += 4; calls++; return w; }
int main(int c, char**v){
  unif01_Gen *g = unif01_CreateExternGenBits(v[2] ? v[2] : "gen", next32);
  double nb = c > 3 ? atof(v[3]) : 1073741824.0;
  if (!strcmp(v[1],"small")) bbattery_SmallCrush(g);
  else if (!strcmp(v[1],"rabbit")) bbattery_Rabbit(g, nb);
  else if (!strcmp(v[1],"alphabit")) bbattery_Alphabit(g, nb, 0, 32);
  fprintf(stderr, "words_used %llu\n", calls); return 0; }

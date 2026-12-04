// The 9B's kernel set: everything chat.cl has, plus the SWAR products and the speculative decoding with the MTP
// head (spec.h).

#define TQ_BANKED_ABI
#include "chat.cl"
#include "spec.h"

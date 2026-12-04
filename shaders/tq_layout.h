#ifndef GARLIC_TQ_LAYOUT_H
#define GARLIC_TQ_LAYOUT_H

#define TQ_BANK_OFFSET(pos, bank_tokens, stride) (((pos) / (bank_tokens)) * (stride))
#define TQ_BANK_POS(pos, bank_tokens) ((pos) % (bank_tokens))
#define TQ_THIRD_BANK(pos, bank_tokens) ((pos) >= 2 * (bank_tokens))
#define TQ_BANK_CAPACITY(pos, bank_tokens, tail_tokens) (TQ_THIRD_BANK(pos, bank_tokens) ? (tail_tokens) : (bank_tokens))
#define TQ_PART_INDEX(head, block, stride) ((head) * (stride) + (block))

#endif

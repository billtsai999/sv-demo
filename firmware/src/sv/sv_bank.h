/*
 * Voiceprint bank: up to SV_BANK_MAX embeddings of accepted verifications in different places, kept in RRAM
 * (Zephyr Settings, subtree "svb", one small record per slot) next to the enrolled voiceprint.
 *
 * The enrolled voiceprint (the ANCHOR) is never changed. At verification the bank entries most similar to the
 * current utterance (top-k) are averaged and combined with the anchor, the same way as an enrollment in two places:
 *
 *     score = max( cos(e, anchor),  cos(e, normalize(anchor + SV_BANK_WEIGHT * normalize(mean(top-k)))) )
 *
 * What goes into the bank (see sv_app.c): only verifications that the ANCHOR ALONE accepted (so the bank can
 * never pull in an utterance that it made acceptable itself), with a clean signal (SNR) and not already covered
 * by a similar entry (novelty), so the slots spread over different places. When full, the oldest entry is replaced.
 * Entries stored by button confirmation are flagged and limited to SV_BANK_MAX_CONFIRMED (sv_bank_add_confirmed).
 * Entries are stored as int8 (128 bytes each).
 */
#ifndef SV_BANK_H_
#define SV_BANK_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SV_BANK_DIM 128
#ifndef SV_BANK_MAX
#define SV_BANK_MAX 40
#endif
/* entries stored by button confirmation (sv_app.c SV_CONFIRM_ENABLE): at most this many of the SV_BANK_MAX */
#if !defined(SV_BANK_MAX_CONFIRMED) && defined(CONFIG_SV_BANK_MAX_CONFIRMED)
#define SV_BANK_MAX_CONFIRMED CONFIG_SV_BANK_MAX_CONFIRMED
#endif
#ifndef SV_BANK_MAX_CONFIRMED
#define SV_BANK_MAX_CONFIRMED 10
#endif

/* Load the entries made for this tag (model + front-end); entries of another tag are deleted. Returns count. */
int sv_bank_init(uint32_t tag);

int sv_bank_count(void);

/* Highest cosine between v (L2-normalized) and any entry; -1 if the bank is empty. */
float sv_bank_max_sim(const float *v);

/*
 * Mean of the k entries most similar to v (L2-normalized result) in out.
 * Returns the number of entries used (0: bank empty, out untouched).
 */
int sv_bank_topk_mean(const float *v, int k, float *out);

/* Store v (L2-normalized) in a free slot, or over the oldest entry. Returns the slot or a negative error. */
int sv_bank_add(const float *v);

/*
 * Store v as a CONFIRMED entry (the user pressed the confirm button). While fewer than SV_BANK_MAX_CONFIRMED
 * confirmed entries exist it goes to a free slot / over the oldest entry; otherwise it replaces the oldest
 * CONFIRMED entry, so confirmations can never take more than SV_BANK_MAX_CONFIRMED slots.
 */
int sv_bank_add_confirmed(const float *v);

/* Number of confirmed entries. */
int sv_bank_count_confirmed(void);

/* Remove all entries (RAM and RRAM). */
int sv_bank_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* SV_BANK_H_ */

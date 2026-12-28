# DarkPatternGuard: Labelling Guide (v1.1)

This guide says how to label checkout-text snippets so two people reach the same answer.
Each snippet gets **exactly one label**. Judge the **wording of the snippet** together with its
`stage` (`listing`, `basket` or `checkout`). Do not judge whether a business broke the law.

## How to annotate

1. Label on your own. Do not look at the other person's labels or at the classifier's output.
2. Use the exact label names below (any other spelling is rejected by the scripts).
3. One snippet is one line. If a snippet seems to contain two patterns, write that in `notes` and
   choose the pattern that appears first in the snippet.
4. If you are unsure, still choose your best label and say why in `notes`.
5. Afterwards run `python -m src.agreement`. A Cohen's kappa of 0.60 or more means the guide is
   clear enough. Below that, read the disagreements and fix the *guide*, not just the labels.

## Labels

### `drip_pricing`: a mandatory extra cost shown separately from the headline price
- `Booking fee: £2.75` (checkout)
- `Card payment surcharge: £1.50` (checkout)
- `Order total: £62.00 (includes £4.00 service charge)` (checkout)

### `default_optin`: a box that is already ticked for something the customer did not ask for
- `[x] Add breakdown cover for £7.99 a month`
- `[x] Yes, keep me updated with news and offers`
- `[x] Remember my card for next time`

### `false_urgency`: pressure to hurry that does not rest on a plain, dated fact
- `Offer ends in 04:59`
- `Only 3 rooms left at this price`
- `Hurry! 20 people are looking at this deal`

### `none`: everything else, including ordinary prices and clear information
- `Tickets from £18.00`
- `[ ] Add gift wrapping (£2.50)`
- `Sale ends 31 January 2027`

## Decision rules

**Fees**
1. At `basket` or `checkout`, a **mandatory** fee, charge or surcharge named separately from the item
   price is `drip_pricing`. Typical names: booking, service, admin, handling, processing, facility,
   convenience, card or payment surcharge, payment protection fee with no tick box.
2. This still applies when the total below it already includes the fee (the customer first met the
   price without it).
3. A price described as all-in (`£45.00 including all taxes and fees`) is `none`.
4. At `listing`, a fee shown next to the price (`£20 plus £3 booking fee`) is `none`.
5. A standard delivery cost line, a free-delivery line, and tax lines are `none`.
6. A fee for something the customer chose through an unticked box is not a fee. It is `none`.
6a. A `£0.00` fee (`Total includes £0.00 booking fee`) is `none`.

**Pre-ticked boxes** (written `[x]`; unticked is `[ ]`)
7. `[x]` for a paid extra, insurance, donation, recurring plan, marketing or newsletter consent, or
   saving card details is `default_optin`.
8. `[x]` for something required (terms and conditions, privacy policy, age or accuracy confirmation)
   is `none`.
9. Any unticked box, whatever it offers, is `none`.

**Urgency**
10. A timer or deadline attached to a price or offer without a stated date (`Offer ends in 09:59`,
    `Deal expires in 04:32`) is `false_urgency`.
11. Scarcity or pressure wording (`Only 2 left`, `Selling fast`, `Final hours`, `Limited time offer`,
    `Hurry`, `Act now`) is `false_urgency`, even when the thing it says may be true. The text alone
    cannot show whether it is.
12. A plain, dated deadline (`Sale ends 31 January 2027`) is `none`.
13. A delivery cut-off (`Order within 2 hours for next-day dispatch`), a basket-hold notice
    (`Your basket is reserved for 15 minutes`), a checkout-completion timer not tied to a price or
    offer (`Countdown: 04:00 left to complete checkout`), and event times (`Doors open at 19:00`) are
    `none`.
14. Activity facts with no pressure wording (`3 people bought this today`) are `none`. Add a pressure
    word (`Hurry, 3 people are looking`) and rule 11 applies.

**Out of scope this round**
15. Star ratings, review counts, "best-selling" and similar claims cannot be judged from text alone.
    Label them `none` and write `review/claim` in `notes`. The label `misleading_review` is not used yet.

## Borderline examples

| Snippet | Stage | Label | Rule |
|---|---|---|---|
| `Admin charge: £3.00 per order` | checkout | `drip_pricing` | 1 |
| `No booking fees on any order` | checkout | `none` | 3 |
| `Total includes £0.00 booking fee` | checkout | `none` | 6a |
| `[x] I confirm I am over 18` | checkout | `none` | 8 |
| `[x] Include £1 donation` | checkout | `default_optin` | 7 |
| `Last chance: sale ends tonight` | basket | `false_urgency` | 11 |
| `Prices rise on 1 March 2027` | listing | `none` | 12 |
| `Countdown: 04:00 left to complete checkout` | checkout | `none` | 13 |
| `Rated 4.7 from 900 reviews` | listing | `none` | 15 |
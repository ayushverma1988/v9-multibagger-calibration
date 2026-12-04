# V13 public data fallback, 4 December 2026 IST

3 December's worker retained the official raw file but lacked a complete timely bundle. It scored 325/3,223, against 1,442/3,222 on 2 December; 728 were needed to register the 3 December cohort. The capture's generic 403 does not identify a URL. The proposed patch makes the failing stage, route, HTTP status and actual observation time explicit. It also permits a bounded retry on known alternate public routes.

## Routes and proof

| Input | Preferred route | Backup and limit | Observed on 4 Dec IST (retrospective) |
|---|---|---|---|
| NSE raw open/high/low/close/volume and series | Final UDiFF originally served by nsearchives.nseindia.com | Same dated NSE archive at nsearchives.nseindia.in. Require exact trade and business date, NSE/CM, schema and archive bounds. Security-wise NSE history is a targeted cross-check for missing series, not a substitute for a whole-exchange original. | Alternate 3 December file: HTTP 200, 208,329 bytes, SHA256 934552530dacbcbd0eda9609d648ddf0f06ca9f3ea6d52bfbf60b44a8647867a; byte-for-byte match with the original saved on 3 December. |
| NSE calendar and dated corporate-action directory | Public www.nseindia.com endpoints | Same request at www.nseindia.in then betanseapi.nseindia.com. Schema/year checked; failure stays unknown. A valid empty action response never certifies that an interval is free from actions. | Both alternate hosts returned HTTP 200 for the holiday and 3 December action endpoints after the cutoff. |
| Bulk adjusted NSE prices | TejHQ immutable Hugging Face revision | Retry the documented TejHQ public object on data.tejhq.dev **only** when its bytes match the credited immutable publisher file's SHA-256 and length. This is independent delivery, not independent market evidence. No API key. | The R2 adjusted file ended 27 November and had no 3 December rows. R2 raw ended 20 November. Alternate bytes did **not** match the 3 December revision; they must not be used instead of it. The immutable adjusted file had 2,998 dated rows before NSE reconciliation. |
| Financials and company announcements | NSE original XBRL/PDF | Issuer-filed original at BSE, then signed company Investor Relations PDF. Match issuer, dated symbol/ISIN, period, consolidated vs standalone basis, units and original clock. Use BSE prices only for BSE research; never in an NSE series. Third-party ratios can locate gaps but cannot replace conflicted original facts. | Procedure only; this patch does not automate these routes. |
| Total bulk-provider outage | Last genuine, dated adjusted series with exchange evidence | Shadow-test a rolling official NSE store plus identity-bound corporate-action processing. Use verified historic overlaps and exclude unresolved actions and transitions per security; keep cash dividend, split, bonus and complex adjustments separate. A raw-only history can populate research or an outcome-check backlog; do not label it dividend-adjusted. | Remaining engineering; do not count the 3,080 valid raw equity-series rows or the 2,629 late corroborations as additional scored rows. |

Public documentation and source entry points:
- https://www.nseindia.in/all-reports
- https://www.nseindia.in/report-detail/eq_security
- https://www.nseindia.com/companies-listing/corporate-filings-financial-results
- https://www.bseindia.com/corporates/ann.html
- https://huggingface.co/datasets/tejhq/indian-markets
- https://github.com/tejhq/tej-bazaar/blob/master/README.md

## What to verify before repinning

1. Run the capture and consumer checks together on a research branch; apply the same allowlist in both. A successful receipt keeps the immutable canonical identity plus the chosen retrieval route, clock, hash and length. A synthetic or after-cutoff receipt cannot stand in for a real timed capture.
2. Shadow one real scheduled market session at the existing times. Exercise controlled primary failure without changing live inputs. Compare scoreable rows and blocked reasons to the regular worker, and measure how many alternate rows pass exact date, series, symbol/ISIN, current coverage and adjustment checks. Compare immutable ledger/model bytes and carry existing schedules and meaningful-alert rules unchanged. A later run cannot recover the old forecast cutoff.
3. If the backup qualifies independently, keep the same scoring, coverage floor, dual RSI and fixed heads. Treat the timed archive and diagnostics separately from entry and action evidence. Roll back by retaining the current production pins if any fallback check fails.
4. Keep a backlog for larger coverage expansion in this order: store original exchange bars and notices as separate dated inputs; perform a four-year reconstruction for missing NSE names in paper-only mode; verify security continuity, adjustment factors and scoring parity on a new prospective shadow cohort; then decide whether to enable by segment. An unlisted or nontrading name can still have an issuer filing without an eligible market row.

Engineering: targeted local capture tests passed; there is no production deployment in this patch. Earliest live evidence is the next successful scheduled test session; additional official-history work depends on exchange availability and verified action receipts. The existing mature outcome horizons still require elapsed market time.

| measurement | exact | lossy-moe-reroute |
|---|---|---|
| one user, chat: TG (median of 27, tok/s) | 86.5 | - |
| one user, code: TG (median of 27, tok/s) | 150.8 | - |
| 12 users, code: TG while all users decode (median of 3, tok/s) | 391.6 | - |
| 12 users, code: all tokens over the whole run (median of 3, tok/s) | 346.1 | - |
| 16 users, chat: TG while all users decode (median of 3, tok/s) | 281.2 | 322.5 |
| 16 users, chat: all tokens over the whole run (median of 3, tok/s) | 254.7 | 285.6 |
| 16 users, code: TG while all users decode (median of 3, tok/s) | 438.8 | 511.1 |
| 16 users, code: all tokens over the whole run (median of 3, tok/s) | 384.0 | 446.2 |
| 16 users, copies: TG while all users decode (median of 3, tok/s) | 477.8 | 562.5 |
| 16 users, copies: all tokens over the whole run (median of 3, tok/s) | 443.5 | 513.6 |
| 24 users, code: TG while all users decode (median of 3, tok/s) | 508.7 | - |
| 24 users, code: all tokens over the whole run (median of 3, tok/s) | 443.8 | - |
| 32 users, chat: TG while all users decode (median of 3, tok/s) | 367.3 | 421.7 |
| 32 users, chat: all tokens over the whole run (median of 3, tok/s) | 337.1 | 377.8 |
| 32 users, code: TG while all users decode (median of 3, tok/s) | 539.3 | 623.6 |
| 32 users, code: all tokens over the whole run (median of 3, tok/s) | 475.8 | 544.1 |
| 32 users, copies: TG while all users decode (median of 3, tok/s) | 592.8 | 675.5 |
| 32 users, copies: all tokens over the whole run (median of 3, tok/s) | 542.4 | 615.6 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 28,161: 2.6 s, 10,953 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 117,800: 10.2 s, 11,492 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 235,637: 20.5 s, 11,479 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 461,514: 40.8 s, 11,318 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 775,952: 70.9 s, 10,940 | - |
| a 200K-token cold prompt arriving beside 4 decoders | first token 38.2 s; the decoders' longest silence while answering 0.52 s; short prompts' first token 0.5 s median, 0.91 s slowest | - |
| a 900K-token cold prompt arriving beside 4 decoders | first token 130.8 s; the decoders' longest silence while answering 0.62 s; short prompts' first token 0.67 s median, 1.65 s slowest | - |
| a 200K-token cold prompt arriving beside 16 decoders (median of 3) | first token 45.4 s; the decoders' longest silence while answering 0.48 s; short prompts' first token 0.49 s median | - |
| agent edit sessions, thinking high | 128.0 tok/s, first token 0.24 s median, 248 turns, tasks passed 66/72 | - |
| agent edit sessions, thinking off | 136.2 tok/s, first token 0.26 s median, 267 turns, tasks passed 66/72 | - |

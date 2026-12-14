"""Summary macros and statement checks of Paper A (imported by code/sa_tables.py).

A summary macro condenses several cells into the one number that a sentence prints (a range,
a count of intervals that exclude zero). A statement check, claim(ok, text), records whether
the results support a sentence of the article; code/sa_report.py lists the statements that
fail and those whose data are missing (ok = None).
"""
import sa_report as R
import sa_tables as TB

put, claim, V, num, numb, pct = R.put, R.claim, R.V, R.num, R.numb, R.pct
has, b, SIZES, SMALL, REF, EV, EV5, NLAB = TB.has, TB.b, TB.SIZES, TB.SMALL, TB.REF, TB.EV, TB.EV5, TB.NLAB
BOWM = ["NB", "LR", "LR-count", "MLP"]          # the bag-of-words models
LEARNED = TB.LEARNED                            # with the frozen encoder
S = R.S


def vals(keys):
    """Values of the macros that exist."""
    return [V(k) for k in keys if has(k) and V(k) is not None]


def rng(tag, keys, d=1, absolute=False, fmt=None, need=None):
    """Macros <tag>@min, <tag>@max (and @absmin, @absmax) over the cells in `keys`; nothing if cells are missing."""
    keys = list(keys)
    v = vals(keys)
    if not v or (need is not None and len(v) < need) or (need is None and len(v) < len(keys)):
        return None
    f = fmt or (lambda x: numb(x, d))
    put(tag + "@min", min(v), f(min(v)))
    put(tag + "@max", max(v), f(max(v)))
    a = [abs(x) for x in v]
    put(tag + "@absmin", min(a), f(min(a)))
    put(tag + "@absmax", max(a), f(max(a)))
    return v


def excl(name):
    """+1 / -1 if the interval of a contrast lies above / below zero, 0 if it includes zero, None if missing."""
    if not has(f"dlo@{name}"):
        return None
    return 1 if V(f"dlo@{name}") > 0 else (-1 if V(f"dhi@{name}") < 0 else 0)


def all_sign(names, sign):
    e = [excl(n) for n in names]
    return None if any(x is None for x in e) else all(x == sign for x in e)


# ====================================================================== 5.1 reference setting
for es in ("idtest", "test"):
    v = vals(f"f1@{b('tweets', REF, mo, es)}" for mo in BOWM)
    if len(v) == 4:
        put(f"refmin@tweets@{es}", min(v), num(min(v)))
        put(f"refmax@tweets@{es}", max(v), num(max(v)))
        put(f"refspread@tweets@{es}", max(v) - min(v), num(max(v) - min(v)))
claim(all_sign([f"NB-LR@{d}@test@{REF}@f1" for d in ("yelp", "amazon")], -1), "5.1 NB is behind LR on both review domains at the reference setting")
claim(all_sign([f"NB-LR-count@{d}@test@{REF}@f1" for d in ("yelp", "amazon")], -1) and all_sign([f"LR-LR-count@{d}@test@{REF}@f1" for d in ("yelp", "amazon")], 1)
      if excl(f"LR-LR-count@yelp@test@{REF}@f1") is not None else None, "5.1 LR-count lies between NB and LR on the reviews")
for d in ("yelp", "amazon"):
    a, c, e_ = (V(f"d@{n}") for n in (f"NB-LR@{d}@test@{REF}@f1", f"NB-LR-count@{d}@test@{REF}@f1", f"LR-LR-count@{d}@test@{REF}@f1"))
    claim(None if a is None else abs(c) > abs(e_), f"5.1 most of the NB-LR distance on {d} is between NB and LR-count")
    claim(excl(f"NB-LR@{d}@test@full@f1") == -1 and min(BOWM, key=lambda mo: V(f"f1@{b(d, 'full', mo, 'test')}")) == "NB",
          f"5.1 NB is last and behind LR on {d} with the whole pool")
claim(excl(f"LR-MLP@tweets@idtest@{REF}@f1") == -1, "5.1 the MLP is ahead of LR on Tweets-ID")
claim(excl(f"NB-LR@tweets@idtest@{REF}@f1") == 0, "5.1 NB and LR do not differ on Tweets-ID at the reference setting")
claim(excl(f"NB-LR@tweets@test@{REF}@f1") == 1 and max(BOWM, key=lambda mo: V(f"f1@{b('tweets', REF, mo, 'test')}")) == "NB",
      "5.1 NB is first on the official tweet split and ahead of LR")

# ====================================================================== 5.2 NB against LR
for d in ("yelp", "amazon", "yelp20", "amazon20"):
    rng(f"nblr@{d}", [f"d@NB-LR@{d}@test@{n}@f1" for n in SIZES])
names = [f"NB-LR@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in SIZES]
put("nblr@reviews@n", len(names), str(len(names)))
claim(all_sign(names, -1), "5.2 NB minus LR excludes zero (negative) at every size on both review domains")
for d in ("yelp", "amazon"):
    small = [abs(V(f"d@NB-LR@{d}@test@{n}@f1")) for n in SMALL]
    large = [abs(V(f"d@NB-LR@{d}@test@{n}@f1")) for n in SIZES if n not in SMALL]
    claim(max(small) > max(large), f"5.2 the NB-LR distance on {d} is largest below 500 documents")
# hindsight sensitivity at the sizes without validation data
keys = [f"sp@{d}@{n}@NBbest-LRsel" for d in ("yelp", "amazon") for n in SMALL]
v = rng("sp@reviews@NBbest-LRsel", keys)
claim(None if v is None else max(v) < 0, "5.2 even the best alpha in hindsight leaves NB below the selected LR on whole reviews (50 to 200 documents)")
claim(None if not has("f1sd@yelp@50@NB@test") else V("f1sd@yelp@50@NB@test") > 5, "5.2 NB varies strongly between samples of 50 Yelp reviews")
# re-tuning (E1c)
RS = ["500", "1000", "2000", "5000", "10000", "20000"]
for mo in ("NB", "LR"):
    keys = [f"d@retuned-fixed@{mo}@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in RS]
    v = vals(keys)
    if len(v) == len(keys):
        put(f"retunegain@{mo}@reviews@max", max(v), numb(max(v)))
        if mo == "NB":
            best = max(keys, key=lambda k: V(k))
            claim("@yelp@test@1000@" in best, "5.2 the largest gain of NB from re-tuning is on Yelp with 1,000 documents")
names = [f"NB-LR@retuned@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in RS]
put("nbctl@retuned@reviews@n", len(names), str(len(names)))
claim(all_sign(names, -1), "5.2 with both models re-tuned, NB minus LR excludes zero at every size on the reviews")
claim(all_sign([f"NB-LR@{d}@test@{n}@thr" for d in ("yelp", "amazon") for n in RS + ["full"]], -1), "5.2 with validation thresholds NB stays behind LR on the reviews")
claim(all_sign([f"NB-LR@{d}@test@{n}@auc" for d in ("yelp", "amazon") for n in SIZES], -1), "5.2 the AUC of NB is below that of LR at every size on the reviews")
claim(all_sign([f"NB-LR-count@yelp@test@{n}@f1" for n in SIZES], -1), "5.2 LR-count is ahead of NB on Yelp at every size")
claim(excl("NB-LR-count@amazon@test@100@f1") in (0, 1) and excl("NB-LR-count@amazon@test@200@f1") in (0, 1)
      and all_sign([f"NB-LR-count@amazon@test@{n}@f1" for n in SIZES if n not in SMALL], -1),
      "5.2 on Amazon NB is level with or ahead of LR-count at 100 and 200 documents and behind from 500 on")
# for the abstract: the range of |NB - LR| over the sizes on whole reviews and on the cut reviews
rng("nblr@reviews", [f"d@NB-LR@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in SIZES])
rng("nblr@short", [f"d@NB-LR@{d}@test@{n}@f1" for d in ("yelp20", "amazon20") for n in SIZES])
# short texts
claim(all(V(f"d@-short-whole@LR@{d}@{REF}@f1") > V(f"d@-short-whole@NB@{d}@{REF}@f1") > 0 for d in ("yelp", "amazon"))
      if has(f"d@-short-whole@LR@yelp@{REF}@f1") else None, "5.2 cutting the reviews costs LR more than NB")
claim(all_sign([f"gapchange-short@NB-LR@{d}@{n}@f1" for d in ("yelp", "amazon") for n in SIZES], 1), "5.2 the NB-LR gap changes in favour of NB on the cut reviews at every size")
v = vals(f"d@gapchange-short@NB-LR@yelp@{n}@f1" for n in ("500", REF))
claim(None if len(v) < 2 else True, "5.2 gap changes on Yelp exist")
claim(excl("NB-LR@yelp20@test@50@f1") == -1 and excl("NB-LR@yelp20@test@100@f1") == -1, "5.2 LR ahead on Yelp-20 with 50 and 100 documents")
pos = [n for n in SIZES if excl(f"NB-LR@yelp20@test@{n}@f1") == 1]
claim(pos == ["500", "1000", "2000", "5000", "10000"], f"5.2 NB ahead on Yelp-20 with 500 to 10,000 documents (found: {pos})")
rng("nbpos@yelp20", [f"d@NB-LR@yelp20@test@{n}@f1" for n in pos])
claim(excl(f"NB-LR@yelp20@test@{REF}@f1") == 0 and excl("NB-LR@yelp20@test@full@f1") == 0, "5.2 no difference on Yelp-20 with 20,000 and 50,000 documents")
claim(all_sign([f"NB-LR@amazon20@test@{n}@f1" for n in ("1000", "2000", "5000", "10000", "20000", "full")], -1), "5.2 LR ahead on Amazon-20 from 1,000 documents on")
claim(all_sign([f"NB-LR-count@yelp20@test@{n}@f1" for n in ("100", "200", "500", "1000", "2000", "5000")], 1)
      and all_sign([f"NB-LR-count@amazon20@test@{n}@f1" for n in ("50", "100", "200", "500")], 1)
      and excl("NB-LR-count@yelp20@test@full@f1") == -1 and excl("NB-LR-count@amazon20@test@full@f1") == -1,
      "5.2 on counts NB is ahead on the short texts at small sizes and behind with the largest training sets")
v = vals(f"d@NB-LR@{d}@test@{n}@f1" for d in ("yelp20", "amazon20") for n in SIZES)
if v:
    put("nbpos@short@max", max(v), numb(max(v)))
# tweets
claim(all_sign([f"NB-LR@tweets@idtest@{n}@f1" for n in ("50", "100", "200", "500", "1000", "2000", "5000")], 1)
      and excl("NB-LR@tweets@idtest@10000@f1") == 0 and excl(f"NB-LR@tweets@idtest@{REF}@f1") == 0,
      "5.2 NB ahead on Tweets-ID up to 5,000 tweets, no difference with 10,000 and 20,000")
rng("nblrauc@tweets", [f"d@NB-LR@tweets@idtest@{n}@auc" for n in SIZES if n != "full"])
claim(excl("NB-LR@tweets@idtest@50@auc") == 0 and excl("NB-LR@tweets@idtest@100@auc") == 0, "5.2 the AUC of NB and LR does not differ with fewer than 200 tweets")
claim(excl("NB-LR@tweets@idtest@500@thr") == 1 and excl("NB-LR@tweets@idtest@1000@thr") == 1
      and all(excl(f"NB-LR@tweets@idtest@{n}@thr") == 0 for n in ("2000", "5000", "10000", REF)),
      "5.2 with validation thresholds NB is ahead with 500 and 1,000 tweets and not from 2,000 on")
claim(None if not has("d@NB-LR@balanced@tweets@idtest@500@f1") else 0 < V("d@NB-LR@balanced@tweets@idtest@500@f1") < V("d@NB-LR@tweets@idtest@500@f1"),
      "5.2 class weights reduce the lead of NB with 500 tweets")
claim(None if not has("pp@tweets@50@LR@idtest") else V("pp@tweets@50@LR@idtest") > 95 and V("pp@tweets@50@NB@idtest") < 90, "5.2 LR predicts positive for almost every tweet with 50 tweets")

# ====================================================================== 5.3 the MLP
rng("mlplr@reviews", [f"d@LR-MLP@{d}@test@{n}@f1" for d in ("yelp", "amazon", "yelp20", "amazon20") for n in RS + ["full"]])
claim(all_sign([f"LR-MLP@tweets@idtest@{n}@f1" for n in RS], -1), "5.3 the MLP is ahead of LR on Tweets-ID at every size")
maj = V(f"f1@{b('tweets', REF, 'Majority', 'idtest')}")
claim(all(abs(V(f"f1@{b('tweets', n, 'MLP', 'idtest', 'curve_mlp_epochs')}") - maj) < 4 for n in ("500", "1000", "2000")),
      "5.3 with the epoch budget and early stopping the MLP stays near the majority baseline on tweets (500 to 2,000)")
claim(V(f"f1@{b('tweets', '1000', 'MLP', 'idtest', 'curve_mlp_epochs-nostop')}") > 60 and V(f"f1@{b('tweets', '500', 'MLP', 'idtest', 'curve_mlp_epochs-nostop')}") < 50,
      "5.3 without early stopping the MLP recovers with 1,000 and 2,000 tweets but not with 500")
v = vals(f"d@-mlp_epochs-updates@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in ("500", "1000", "2000", "5000", "10000"))
claim(None if not v else max(v) == V("d@-mlp_epochs-updates@amazon@test@500@f1"), "5.3 the largest cost of the epoch budget on reviews is on Amazon with 500 documents")
rng("sched@reviews@large", [f"d@mlp_epochs-updates@{d}@test@{n}@f1" for d in ("yelp", "amazon") for n in ("5000", "10000")])

# ====================================================================== 5.5 the official tweet split
MS = [mo for mo in LEARNED if has(f"f1@{b('tweets', REF, mo, 'idtest')}")]
v = vals(f"d@labelshift@{mo}@{REF}" for mo in MS)
if v:
    put("labelshift@min", min(-x for x in v), numb(min(-x for x in v)))
    put("labelshift@max", max(-x for x in v), numb(max(-x for x in v)))
    claim(all(excl(f"labelshift@{mo}@{REF}") == -1 for mo in MS), "5.5 every model loses under the pure label shift")
rng("docshift", [f"d@docshift@{mo}@{REF}" for mo in MS])
claim([mo for mo in MS if mo != "MiniLM-LR" and excl(f"docshift@{mo}@{REF}") != 0] == ["MLP"], "5.5 among the bag-of-words models only the MLP changes distinguishably under the document shift at pool proportions")
claim(excl(f"docshift@MiniLM-LR@{REF}") == 1, "5.5 the encoder gains under the document shift at pool proportions")
claim(excl(f"official-id@NB@{REF}") == 1 and excl(f"official-id@LR@{REF}") == -1 and excl(f"official-id@LR-count@{REF}") == -1 and excl(f"gapchange-official-id@NB-LR@{REF}") == 1,
      "5.5 NB gains and LR and LR-count lose from Tweets-ID to the official split")
claim(None if not has(f"d@gapchange-labelshift@NB-LR@{REF}") else abs(V(f"d@gapchange-labelshift@NB-LR@{REF}")) < 1, "5.5 the label shift hardly changes the NB-LR difference")
rng("ppid", [f"pp@{b('tweets', REF, mo, 'idtest')}" for mo in MS], fmt=num)
pp = {mo: V(f"pp@{b('tweets', REF, mo, 'test')}") for mo in MS}
true = V("card@tweets@pos_rate_test")
claim(min(pp, key=lambda m: abs(pp[m] - true)) == "NB" and min(pp, key=pp.get) == "NB", "5.5 the predicted positive share of NB falls most and is closest to the true share on the official split")
claim(excl(f"docshift-auc@NB@{REF}") == 1 and excl(f"docshift-auc@LR@{REF}") == -1, "5.5 the AUC of NB rises and that of LR falls on the official split")
rp = S[(S.experiment == "reg_path") & (S.domain == "tweets")]
for mo in ("NB", "LR", "LR-count"):
    for es in ("test", "idtest"):
        g = rp[(rp.model == mo) & (rp.evalset == es)]
        if len(g):
            put(f"rp@{mo}@{es}@max", 100 * g.macro_f1_mean.max(), pct(g.macro_f1_mean.max()))
            put(f"rp@{mo}@{es}@min", 100 * g.macro_f1_mean.min(), pct(g.macro_f1_mean.min()))
            put(f"rp@{mo}@{es}@n", len(g), str(len(g)))
claim(None if not has("rp@LR@test@max") else V("rp@LR@test@max") < V(f"f1@{b('tweets', REF, 'NB', 'test')}"), "5.5 LR stays below NB on the official split over its whole regularisation path")
rng("premls", [f"premls@{b('tweets', REF, mo, 'idtest')}" for mo in MS], fmt=num)
v = rng("emls@gain", [f"d@em-plain@{mo}@idtest-ls@{REF}" for mo in MS])
rng("oraclels@gain", [f"d@oracle-plain@{mo}@idtest-ls@{REF}" for mo in MS])
claim(all(excl(f"em-plain@{mo}@idtest-ls@{REF}") == 1 for mo in MS), "5.5 the EM correction raises macro-F1 for every model under the pure label shift")
claim(all(excl(f"em-plain@{mo}@test@{REF}") == -1 for mo in MS), "5.5 the EM correction lowers macro-F1 for every model on the official split")
rng("emofficial@loss", [f"d@-em-plain@{mo}@test@{REF}" for mo in MS])
claim(all(V(f"prem@{b('tweets', REF, mo, 'test')}") < true - 5 for mo in MS), "5.5 EM underestimates the positive share on the official split for every model")
claim(excl(f"oracle-plain@LR@test@{REF}") == 0 and excl(f"oracle-plain@NB@test@{REF}") == -1, "5.5 the correction with the true proportion does not help LR and hurts NB on the official split")
st = None
import os  # noqa: E402
import pandas as pd  # noqa: E402
f = os.path.join(R.A_RES, "shift_tokens.csv")
if os.path.exists(f):
    st = pd.read_csv(f, keep_default_na=False)
    put("shifttok@n", 14, "14")
    top = list(st.sort_values("rank").token[:14])
    claim("tomorrow" in top and "may" in top and "trump" in top, "5.5 tomorrow, may and trump are among the 14 tokens of the table")
claim(None if not has("domauc@test@all") else V("domauc@test@all") > 95 and abs(V("domauc@idtest@all") - 50) < 5 and (not has("domauc@val@all") or abs(V("domauc@val@all") - 50) < 5),
      "5.5 the pool is separable from the official split and not from Tweets-ID or the validation split")

# ====================================================================== 5.6 bigrams
BW = ["NB", "LR", "MLP"]
keys = [f"d@bigram-unigram@{a}@{d}@test@{REF}" for a in BW for d in ("yelp", "amazon")]
v = rng("bigram@reviews@20000", keys)
claim(all_sign([k[2:] for k in keys], 1), "5.6 bigrams help every model on whole reviews with 20,000 documents")
if v:
    claim(all(V(f"d@bigram-unigram@NB@{d}@test@{REF}") == max(V(f"d@bigram-unigram@{a}@{d}@test@{REF}") for a in BW) for d in ("yelp", "amazon")), "5.6 bigrams help NB most at 20,000")
keys = [f"d@bigram-unigram@retuned@{a}@{d}@test@{n}" for a in ("NB", "LR") for d in ("yelp", "amazon") for n in ("2000", REF)]
rng("bigramrt@reviews", keys)
claim(all_sign([k[2:] for k in keys], 1), "5.6 after re-tuning bigrams help NB and LR on reviews at both sizes")
claim(excl("bigram-unigram@NB@yelp@test@2000") == -1 and excl("bigram-unigram@retuned@NB@yelp@test@2000") == 1, "5.6 NB on Yelp with 2,000 documents: loss with the selected alpha, gain after re-tuning")
claim(excl("bigram-unigram@retuned@NB@tweets@idtest@2000") == -1 and excl("bigram-unigram@retuned@LR@tweets@idtest@2000") == -1, "5.6 bigrams hurt on Tweets-ID with 2,000 tweets even after re-tuning")
claim(all(excl(f"bigram-unigram@{a}@tweets@idtest@{REF}") == 0 for a in BW), "5.6 no change on Tweets-ID with 20,000 tweets excludes zero")

# ====================================================================== 5.7 stress settings
rng("wd50@reviews@disc", [f"d@clean-to@{a}@{d}@test@wd@0.5@f1" for a in ("LR", "MLP") for d in ("yelp", "amazon")])
rng("wd50@reviews@NB", [f"d@clean-to@NB@{d}@test@wd@0.5@f1" for d in ("yelp", "amazon")])
WD, RARE = ["0.1", "0.2", "0.3", "0.5"], ["2", "5", "10", "25", "50"]
keys = [f"d@tt-to@{a}@{d}@test@wd@{lev}@f1" for a in BW for d in ("yelp", "amazon") for lev in WD]
rng("ttto@wd@reviews", keys)
names = [f"tt-to@{a}@tweets@{es}@wd@{lev}@f1" for a in BW for es in ("idtest", "test") for lev in WD]
if all(has(f"d@{n}") for n in names):
    put("ttto@wd@tweets@n", len(names), str(len(names)))
    put("ttto@wd@tweets@nneg", sum(excl(n) == -1 for n in names), str(sum(excl(n) == -1 for n in names)))
    put("ttto@wd@tweets@npos", sum(excl(n) == 1 for n in names), str(sum(excl(n) == 1 for n in names)))
    put("ttto@wd@tweets@absmax", max(-V(f"d@{n}") for n in names), numb(max(-V(f"d@{n}") for n in names)))
    claim(sum(excl(n) == 1 for n in names) == 0, "5.7 retraining with word dropout never helps on the tweets")
keys = [f"d@clean-{st_}@{a}@{d}@test@rare@50@f1" for st_ in ("to", "tt") for a in BW for d in ("yelp", "amazon")]
v = vals(keys)
if len(v) == len(keys):
    put("rare50@reviews@max", max(v), numb(max(v)))
claim(None if not has("d@clean-tt@NB@amazon@test@rare@50@f1") else V("d@clean-tt@NB@amazon@test@rare@50@f1") < 0 and excl("clean-tt@NB@amazon@test@rare@50@f1") == -1,
      "5.7 NB on Amazon gains from retraining without rare words (k = 50)")
for st_ in ("to", "tt"):
    rng(f"rare50@tweets@idtest@{st_}", [f"d@clean-{st_}@{a}@tweets@idtest@rare@50@f1" for a in BW])
claim(all_sign([f"tt-to@{a}@tweets@idtest@rare@50@f1" for a in BW], 1), "5.7 retraining helps all three models under rare-word removal (k = 50) on Tweets-ID")
claim(None if not has("d@clean-to@NB@tweets@idtest@rare@50@f1") else V("d@clean-to@NB@tweets@idtest@rare@50@f1") > V("d@clean-to@LR@tweets@idtest@rare@50@f1")
      and all(V(f"d@clean-to@NB@{d}@{es}@wd@0.5@f1") < min(V(f"d@clean-to@LR@{d}@{es}@wd@0.5@f1"), V(f"d@clean-to@MLP@{d}@{es}@wd@0.5@f1"))
              for d, es in (("yelp", "test"), ("amazon", "test"), ("tweets", "idtest"))),
      "5.7 NB loses least under word dropout and most under rare-word removal at test time")

# ====================================================================== 5.8 transfer
TMS = [mo for mo in ("NB", "LR", "MLP", "MiniLM-LR") if has(f"f1@{b('yelp', REF, mo, 'xdom_amazon_test')}")]
rng("xfer@rev2tw@idtest", [f"f1@{b(src, REF, mo, 'xdom_tweets_idtest')}" for src in ("yelp", "amazon") for mo in TMS], fmt=num)
rng("xferloss@rev2tw@idtest", [f"d@indomain-transfer@{mo}@{src}>tweets@idtest@f1" for src in ("yelp", "amazon") for mo in TMS])
rng("xfer@tw2rev", [f"f1@{b('tweets', REF, mo, f'xdom_{tgt}_test')}" for tgt in ("yelp", "amazon") for mo in TMS], fmt=num)
claim(all_sign([f"indomain-transfer@{mo}@{a}>{c}@test@f1" for mo in ("NB", "LR") for a, c in (("yelp", "amazon"), ("amazon", "yelp"))], 1),
      "5.8 NB and LR lose in both directions between the review domains")
PAIRS = [(src, tgt, es) for src, tgt, es, _ in TB.PAIRS]
rng("xferem@LR", [f"d@em-plain@LR@{src}>{tgt}@{es}" for src, tgt, es in PAIRS])
claim(None if not has(f"f1em@{b('yelp', REF, 'NB', 'xdom_tweets_idtest')}") else abs(V(f"f1em@{b('yelp', REF, 'NB', 'xdom_tweets_idtest')}") - maj) < 1
      and V(f"prem@{b('yelp', REF, 'NB', 'xdom_tweets_idtest')}") > 95, "5.8 the EM correction collapses for NB from Yelp to tweets")

# ====================================================================== 5.9 calibration
IDS = [("yelp", "test"), ("amazon", "test"), ("tweets", "idtest")]
v = vals(f"eceposplatt@{b(d, REF, mo, es)}" for d, es in IDS for mo in LEARNED)
if v:
    put("eceposplatt@id@max", max(v), num(max(v), 3))
MSC = [mo for mo in LEARNED if has(f"ecepos@{b('tweets', REF, mo, 'test')}")]
rng("ecepos@official", [f"ecepos@{b('tweets', REF, mo, 'test')}" for mo in MSC], fmt=lambda x: num(x, 3))
rng("eceposplatt@official", [f"eceposplatt@{b('tweets', REF, mo, 'test')}" for mo in MSC], fmt=lambda x: num(x, 3))
claim(all(V(f"eceposplatt@{b('tweets', REF, mo, 'test')}") > V(f"ecepos@{b('tweets', REF, mo, 'test')}") for mo in MSC), "5.9 Platt scaling raises the positive-class error of every model on the official split")
for d, es in IDS:
    e = {mo: V(f"ecepos@{b(d, REF, mo, es)}") for mo in BOWM}
    claim(max(e, key=e.get) == "NB", f"5.9 NB has the largest positive-class calibration error among the bag-of-words models on {d}/{es}")
    claim(all(V(f"eceposplatt@{b(d, REF, mo, es)}") < V(f"ecepos@{b(d, REF, mo, es)}") + 0.005 for mo in BOWM), f"5.9 Platt scaling does not raise the error in distribution on {d}/{es}")
    claim(all(abs(V(f"f1platt@{b(d, REF, mo, es)}") - V(f"f1@{b(d, REF, mo, es)}")) < 1.0 for mo in ("LR", "LR-count", "MLP")), f"5.9 Platt scaling costs LR, LR-count and the MLP less than one point of macro-F1 on {d}/{es}")

# ====================================================================== 5.10 errors
EMODS = ["NB", "LR", "MLP"]
keys = [f"err@{d}@test@neg@{mo}@adj2" for d in ("yelp", "amazon") for mo in EMODS]
if all(has(k) for k in keys):
    ex = [k for k in keys if V(k + "lo") > 0 or V(k + "hi") < 0]
    put("negadj2@reviews@n", len(keys), {6: "six"}.get(len(keys), str(len(keys))))
    put("negadj2@reviews@nexcl", len(ex), {0: "none", 1: "one", 2: "two", 3: "three"}.get(len(ex), str(len(ex))))
    claim(ex == ["err@amazon@test@neg@NB@adj2"], f"5.10 only NB on Amazon keeps a negation effect after adjustment for length and class (found {ex})")
rng("negadj2@tweets@idtest", [f"err@tweets@idtest@neg@{mo}@adj2" for mo in EMODS])
rng("negcrude@tweets@idtest", [f"err@tweets@idtest@neg@{mo}@crude" for mo in EMODS])
claim(all(has(f"err@tweets@idtest@neg@{mo}@adj2lo") and V(f"err@tweets@idtest@neg@{mo}@adj2lo") > 0 for mo in EMODS), "5.10 the negation effect on Tweets-ID survives the adjustment for all three models")
keys = [f"err@{d}@test@contrast@{mo}@adj2" for d in ("yelp", "amazon") for mo in EMODS]
rng("conadj2@reviews", keys)
claim(all(has(k + "lo") and V(k + "lo") > 0 for k in keys), "5.10 contrast cues go with more errors in the reviews for every model after adjustment")

# ====================================================================== 5.4 the frozen encoder (statements of manuscript/encoder_text.tex)
G = lambda d, es, n: f"-LR-MiniLM-LR@{d}@{es}@{n}@f1"  # noqa: E731  encoder minus LR
claim(all(excl(G(d, "test", n)) == 1 for d in ("yelp", "amazon") for n in ("50", "500")), "5.4 the encoder leads LR on both review domains with 50 and 500 documents")
claim(all(excl(G(d, "test", n)) == -1 for d in ("yelp", "amazon") for n in ("2000", "5000", "10000", "20000", "full")), "5.4 the encoder is behind LR on both review domains from 2,000 documents on")
claim(all(excl(G(d, "test", "1000")) == 1 for d in ("yelp20", "amazon20")) and all(excl(G(d, "test", "20000")) == 0 for d in ("yelp20", "amazon20")),
      "5.4 on the reviews cut to 20 tokens the encoder leads with 1,000 documents and is level with 20,000")
tw = [n for n in ("50", "100", "200", "500", "1000", "2000", "5000", "10000", "20000") if has(f"d@{G('tweets', 'idtest', n)}")]
claim(len(tw) == 9 and all(excl(G("tweets", "idtest", n)) == 1 for n in tw), "5.4 the encoder leads LR on Tweets-ID at every size")
claim(excl("-NB-MiniLM-LR@tweets@test@20000@f1") == 1 and all(V(f"f1@{b('tweets', REF, 'MiniLM-LR', 'test')}") > V(f"f1@{b('tweets', REF, mo, 'test')}") for mo in MS if mo != "MiniLM-LR"),
      "5.4 the encoder is the best model on the official tweet split")
claim(all(V(f"d@lossdiff@MiniLM-LR-LR@{d}@{es}@wd@0.5@f1") > 0 and V(f"dhi@lossdiff@MiniLM-LR-LR@{d}@{es}@wd@0.5@f1") > 0 for d, es in (("yelp", "test"), ("amazon", "test"), ("tweets", "idtest"))),
      "5.7 with half of the tokens deleted the encoder loses at least as much as LR")
claim(excl("loss@MiniLM-LR@yelp@test@rare@50@f1") == 0
      and all(V(f"d@loss@MiniLM-LR@tweets@{es}@rare@50@f1") > max(V(f"d@loss@{mo}@tweets@{es}@rare@50@f1") for mo in ("NB", "LR", "MLP")) for es in ("idtest", "test"))
      and excl("lossdiff@MiniLM-LR-LR@tweets@test@rare@50@f1") == 1 and excl("-MiniLM-LR-LR@tweets@test@rare@50@f1") == 1,
      "5.7 rare-word removal: nothing on Yelp, more than every bag-of-words model on the tweets, below LR on the official split")
claim(V("d@loss@MiniLM-LR@tweets@test@rareseen@50@f1") > 2 * V("d@loss@MiniLM-LR@tweets@test@unseen@@f1") and V("dlo@loss@MiniLM-LR@tweets@test@rareseen@50@f1") > V("dhi@loss@MiniLM-LR@tweets@test@unseen@@f1"),
      "5.7 the rare words seen in training, not the unseen words, carry the loss of the encoder on the official split")
claim(V("err@tweets@idtest@neg@MiniLM-LR@adj2lo") > 0 and V("err@tweets@idtest@neg@MiniLM-LR@vs=LR@adj2lo") < 0 < V("err@tweets@idtest@neg@MiniLM-LR@vs=LR@adj2hi"),
      "5.10 the negation effect on Tweets-ID holds for the encoder and does not differ distinguishably from that of LR")
claim(V("errwp@yelp@test@MiniLM-LR@curve@long@lo") > V("errwp@yelp@test@MiniLM-LR@curve@short@hi")
      and V("errwp@yelp@test@LR@curve@long@lo") < V("errwp@yelp@test@LR@curve@short@hi") and V("errwp@yelp@test@LR@curve@short@lo") < V("errwp@yelp@test@LR@curve@long@hi"),
      "5.10 the error rate of the encoder grows with the length of Yelp reviews and that of LR does not")
claim(excl("enc@256orig-128joined@yelp@test") == 1 and excl("enc@256joined-128joined@yelp@test") == 1 and excl("enc@256orig-128joined@amazon@test") == 0
      and excl("enc@256orig-128joined@tweets@idtest") == 0, "A the input of the encoder matters on Yelp only")

# ====================================================================== round 2 of the review: statements added or corrected
EP = lambda d, es, mo: V(f"ecepos@{b(d, REF, mo, es)}")  # noqa: E731
IDS = (("yelp", "test"), ("amazon", "test"), ("tweets", "idtest"))
claim(all(min(("NB", "LR", "LR-count", "MLP", "MiniLM-LR"), key=lambda mo: EP(d, es, mo)) == "MiniLM-LR" for d, es in IDS),
      "5.9 the encoder has the lowest positive-class calibration error on all three in-distribution sets")
claim([min(("NB", "LR", "LR-count", "MLP"), key=lambda mo: EP(d, es, mo)) for d, es in IDS] == ["MLP", "LR-count", "LR-count"],
      "5.9 best calibrated bag-of-words model: the MLP on Yelp, LR-count on Amazon and Tweets-ID")
claim(V("err@yelp@test@neg@MiniLM-LR@adj2lo") > 0 and V("err@amazon@test@neg@MiniLM-LR@adj2lo") < 0 < V("err@amazon@test@neg@MiniLM-LR@adj2hi"),
      "5.10 the adjusted negation effect of the encoder remains on Yelp but not on Amazon")
claim(all(excl(G(d, "test", "10000")) == 1 and excl(G(d, "test", "full")) == -1 for d in ("yelp20", "amazon20")),
      "6 on reviews cut to 20 tokens the encoder leads up to 10,000 documents and is behind with the whole pool")
claim(all(V(f"d@loss@MiniLM-LR@{d}@test@rare@50@f1") <= max(V(f"d@loss@{mo}@{d}@test@rare@50@f1") for mo in ("NB", "LR", "MLP")) for d in ("yelp", "amazon")),
      "6 under rare-word removal on the reviews the encoder loses no more than the bag-of-words models")
claim(all(V(f"f1@{b('tweets', REF, 'MiniLM-LR', es)}") > max(V(f"f1@{b('tweets', REF, mo, es)}") for mo in MS if mo != "MiniLM-LR") for es in ("idtest", "test")),
      "5.5 the encoder is first on both tweet test sets")

# ====================================================================== round 3 of the review
claim(excl("NB-LR@amazon20@test@50@f1") == -1 and all(excl(f"NB-LR@amazon20@test@{n}@f1") == 0 for n in ("100", "200", "500")),
      "5.2 on Amazon-20 LR is slightly ahead with 50 documents and not distinguishably different with 100 to 500")
_wd = [k[2:] for k in R.VAL if k.startswith("d@tt-to@") and "@wd@" in k and k.endswith("@f1")]
claim(excl("tt-to@MLP@yelp@test@wd@0.5@f1") == 1 and len(_wd) == 48 and [k for k in _wd if excl(k) == 1] == ["tt-to@MLP@yelp@test@wd@0.5@f1"],
      "5.7 of the 48 word-dropout retraining contrasts only the MLP on Yelp with p = 0.5 lies above zero")
